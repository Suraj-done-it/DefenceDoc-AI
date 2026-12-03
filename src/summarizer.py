"""Evidence-preserving extractive summary baseline.

This is not an abstractive SLM. It selects source sentences and retains page
labels so the user can inspect the evidence. Later, this module can be replaced
or extended with a locally run SLM plus claim-level verification.
"""
from __future__ import annotations
import re

def _sentences(text: str) -> list[tuple[str, str]]:
    # Preserve page markers as sentence metadata.
    output = []
    current_page = "unknown"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        page_match = re.match(r"\[Page\s+(\d+)\]", line)
        if page_match:
            current_page = page_match.group(1)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if len(sentence.split()) >= 5:
                output.append((current_page, sentence))
    return output

def extractive_summary(text: str, max_points: int = 5) -> list[dict]:
    """Select informative source sentences; output is verbatim evidence."""
    candidates = _sentences(text)
    if not candidates:
        return []
    # Lightweight frequency scoring; intentionally deterministic and offline.
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    stop = {
        "the","and","for","that","with","this","from","are","was","were",
        "will","shall","have","has","had","into","under","over","their",
        "they","them","its","which","such","also","than","then","not"
    }
    freq = {}
    for word in words:
        if word not in stop:
            freq[word] = freq.get(word, 0) + 1

    scored = []
    for index, (page, sentence) in enumerate(candidates):
        tokens = [w for w in re.findall(r"[a-zA-Z]{3,}", sentence.lower()) if w not in stop]
        score = sum(freq.get(w, 0) for w in tokens) / max(len(tokens), 1)
        scored.append((score, index, page, sentence))

    selected = sorted(sorted(scored, reverse=True)[:max_points], key=lambda x: x[1])
    return [
        {"page": page, "text": sentence, "type": "verbatim_extractive"}
        for _, _, page, sentence in selected
    ]
