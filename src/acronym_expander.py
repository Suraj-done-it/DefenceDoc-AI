
"""Offline acronym detection for defence procurement documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


DEFAULT_DATA = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "acronyms.json"
)


def load_acronyms(
    path: str | Path = DEFAULT_DATA
) -> list[dict[str, Any]]:
    """Load acronym records from the local JSON registry."""

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_acronym(
    acronym: str,
    context: str = "",
    records=None
) -> dict[str, Any]:
    """Find an acronym in the registry or surrounding context."""

    records = records if records is not None else load_acronyms()

    key = acronym.strip().casefold()

    if not key:
        return {
            "acronym": acronym,
            "expansion": None,
            "status": "not_found",
            "message": "Empty acronym."
        }

    # Step 1: Search local registry
    matches = [
        r for r in records
        if r["acronym"].casefold() == key
    ]

    # Step 2: Check surrounding context
    if not matches:

        pattern = (
            rf"\(\s*{re.escape(acronym.strip())}\s*\)"
        )

        for match in re.finditer(
            pattern,
            context,
            flags=re.IGNORECASE
        ):

            before = context[:match.start()]

            # Preserve words across PDF line breaks
            segment = re.split(
                r"[.!?;]",
                before
            )[-1]

            words = re.findall(
                r"[A-Za-z]+",
                segment
            )

            # Check possible expansion initials
            for start in range(
                max(0, len(words) - 8),
                len(words)
            ):

                candidate_words = words[start:]

                initials = "".join(
                    word[0] for word in candidate_words
                ).upper()

                if initials == key.upper():

                    expansion = " ".join(candidate_words)

                    return {
                        "acronym": acronym,
                        "expansion": expansion,
                        "status": "provisional",
                        "verification_status": "provisional",
                        "message": (
                            "Expansion detected from context. "
                            "Verify against an official source."
                        )
                    }

        return {
            "acronym": acronym,
            "expansion": None,
            "status": "not_found",
            "verification_status": "unverified",
            "message": (
                "Acronym not found in the local registry or context."
            )
        }

    # Step 3: Check verification status
    record = matches[0]

    if record.get("verification_status") != "verified":

        return {
            **record,
            "status": "unverified",
            "message": (
                "Candidate entry only. Verify its source "
                "before relying on this expansion."
            )
        }

    # Step 4: Check expansion
    if not record.get("expansion"):

        return {
            **record,
            "status": "requires_context",
            "message": (
                "More context and a verified source are required."
            )
        }

    # Step 5: Return verified result
    return {
        **record,
        "status": "verified",
        "message": record["expansion"]
    }


def find_acronyms_in_text(
    text: str,
    records=None
) -> list[dict[str, Any]]:
    """Automatically detect acronyms in extracted PDF text."""

    records = records if records is not None else load_acronyms()

    found = []
    detected = set()

    # Step 1: Search acronyms from local registry
    for record in records:

        token = record["acronym"]

        pattern = (
            rf"(?<![A-Za-z0-9])"
            rf"{re.escape(token)}"
            rf"(?![A-Za-z0-9])"
        )

        if re.search(pattern, text, flags=re.IGNORECASE):

            result = find_acronym(token, text, records)

            found.append(result)
            detected.add(token.casefold())

    # Step 2: Detect acronyms written inside brackets
    bracket_pattern = (
        r"\(([A-Za-z][A-Za-z0-9&/-]{1,9})\)"
    )

    for match in re.finditer(bracket_pattern, text):

        token = match.group(1)

        # Ignore normal lowercase words
        if token.islower():
            continue

        # Prevent duplicate detection
        if token.casefold() in detected:
            continue

        result = find_acronym(token, text, records)

        found.append(result)
        detected.add(token.casefold())

    return found
