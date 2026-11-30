"""Build readable text from recognized sign labels.

This is deliberately simple and rule-based. It joins the labels the model
actually recognized into a sentence; it does NOT translate sign language grammar
and never adds words that were not recognized.
"""
from __future__ import annotations

import re

QUESTION_WORDS = {"who", "what", "when", "where", "why", "which", "how", "whose"}


def _display_text(label: str, display: dict | None) -> tuple[str, str | None]:
    entry = (display or {}).get(label)
    if isinstance(entry, dict):
        return str(entry.get("text", label)).strip(), entry.get("type")
    return label.strip(), None


def build_text(tokens: list[str], display: dict | None = None) -> str:
    """Return a sentence for ``tokens`` or ``""`` when there are none."""
    if not tokens:
        return ""
    parts, kinds = [], []
    for tok in tokens:
        text, kind = _display_text(tok, display)
        if text:
            parts.append(text)
            kinds.append(kind)
    if not parts:
        return ""
    sentence = " ".join(parts)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    sentence = re.sub(r"\bi\b", "I", sentence)
    sentence = sentence[0].upper() + sentence[1:]
    first_word = re.split(r"\W+", sentence.lower(), maxsplit=1)[0]
    is_question = kinds[0] == "question" or (kinds[0] is None and first_word in QUESTION_WORDS)
    if sentence[-1] not in ".?!":
        sentence += "?" if is_question else "."
    return sentence
