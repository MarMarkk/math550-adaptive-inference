"""Prompts shared by every strategy."""

from __future__ import annotations

from typing import Optional

SYSTEM = ("Solve the math word problem. Show concise reasoning. "
          "End with a line containing #### followed by the numeric answer only.")


def action_prompts(synthetic: bool = False) -> dict[str, str]:
    base = "Solve the problem." if synthetic else SYSTEM
    return {
        "critique": ("Inspect the draft for arithmetic and reasoning errors. Give concise, "
                     "specific feedback. Do not write a replacement solution."),
        "revise": base + " Use the feedback to check and revise the draft. Keep correct reasoning.",
        "rewrite": base + " Check the draft and independently rewrite the solution.",
    }


def conversation(question: str, instruction: str, draft: Optional[str] = None,
                 feedback: Optional[str] = None) -> list[dict[str, str]]:
    sections = [question]
    if draft is not None:
        sections.append("Draft:\n" + draft)
    if feedback is not None:
        sections.append("Feedback:\n" + feedback)
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": "\n\n".join(sections)}]
