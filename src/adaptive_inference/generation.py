"""Model loading and batched generation (requires torch + transformers and a CUDA GPU)."""

from __future__ import annotations

from typing import Any

from .config import Config
from .parsing import extract


def check_cuda() -> None:
    """Fail early with a useful message, and prove the GPU works with a real operation."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Install a CUDA-enabled PyTorch build (see README).") from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable (PyTorch CUDA build: {torch.version.cuda}). "
            "Check the Python environment and the NVIDIA driver."
        )
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print("CUDA calculation:", (torch.ones(1, device="cuda") + 1).item())


def model_revision(model: str) -> str:
    from huggingface_hub import model_info

    return model_info(model).sha


class Generator:
    """Wraps one causal LM. The tokenizer and the model load lazily and separately, so
    replaying cached outputs only needs the tokenizer."""

    def __init__(self, cfg: Config, revision: str):
        self.cfg = cfg
        self.revision = revision
        self._tokenizer = None
        self._model = None
        self._eos_ids: set[int] | None = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.cfg.model, revision=self.revision,
                                                      padding_side="left")
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            self._tokenizer = tokenizer
        return self._tokenizer

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM

            self._model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model, revision=self.revision, torch_dtype=torch.float16
            ).to("cuda").eval()
            eos = self._model.generation_config.eos_token_id
            self._eos_ids = set(eos if isinstance(eos, list) else [eos])
        return self._model

    @property
    def eos_ids(self) -> set[int]:
        self.model  # noqa: B018 - loads the model, which sets the EOS ids
        assert self._eos_ids is not None
        return self._eos_ids

    def render(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        return len(self.tokenizer(self.render(messages), add_special_tokens=False).input_ids)

    def _stop(self, ids: list[int]) -> int:
        """Length of a generated sequence up to and including the first EOS token."""
        return next((t + 1 for t, token in enumerate(ids) if token in self.eos_ids), len(ids))

    def sample(self, conversations: list[list[dict[str, str]]], seed: int,
               score_all: bool = True) -> tuple[list[list[dict[str, Any]]], list[int]]:
        """Draw ``k`` sampled responses per prompt.

        Each candidate carries the parsed answer, its text, its output token count and its
        mean log probability under the unwarped model distribution. With ``score_all=False``
        only the first draw is scored (the controller never looks at the others).
        Returns the candidates and the prompt token count of each prompt.
        """
        import torch

        tokenizer, model = self.tokenizer, self.model
        torch.manual_seed(seed)
        inputs = tokenizer([self.render(c) for c in conversations], return_tensors="pt",
                           padding=True, add_special_tokens=False).to("cuda")
        width = inputs.input_ids.shape[1]
        input_counts = inputs.attention_mask.sum(dim=1).tolist()
        candidates: list[list[dict[str, Any]]] = [[] for _ in conversations]
        for draw in range(self.cfg.k):
            scored = score_all or draw == 0
            with torch.inference_mode():
                result = model.generate(
                    **inputs, do_sample=True, temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                    max_new_tokens=self.cfg.max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                    return_dict_in_generate=True, output_logits=scored)
                generated = result.sequences[:, width:]
                if scored:
                    logps = torch.stack([
                        logits.float().log_softmax(dim=-1).gather(1, generated[:, step:step + 1]).squeeze(1)
                        for step, logits in enumerate(result.logits)
                    ], dim=1).cpu().numpy()
            for j, ids in enumerate(generated.tolist()):
                stop = self._stop(ids)
                text = tokenizer.decode(ids[:stop], skip_special_tokens=True)
                candidates[j].append(dict(answer=extract(text), text=text, tokens=stop,
                                          score=float(logps[j, :stop].mean()) if scored else None))
            del result, generated
        return candidates, input_counts

    def respond(self, conversations: list[list[dict[str, str]]], seed: int) -> list[dict[str, Any]]:
        """One greedy response per conversation, with input and output token counts."""
        import torch

        tokenizer, model = self.tokenizer, self.model
        torch.manual_seed(seed)
        inputs = tokenizer([self.render(c) for c in conversations], return_tensors="pt",
                           padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, max_new_tokens=self.cfg.max_new_tokens,
                                    pad_token_id=tokenizer.pad_token_id)
        width = inputs.input_ids.shape[1]
        responses = []
        for ids, count in zip(result[:, width:].tolist(), inputs.attention_mask.sum(1).tolist()):
            stop = self._stop(ids)
            responses.append(dict(text=tokenizer.decode(ids[:stop], skip_special_tokens=True),
                                  input_tokens=count, output_tokens=stop))
        return responses
