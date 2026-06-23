"""SHA-256 response fingerprinting for model identity verification.

Each model is fingerprinted by running a fixed set of 50 questions and
hashing the concatenated responses.  This detects silent model swaps,
version changes, or routing differences between runs.
"""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from metascale.api.client import MetascaleClient

logger = structlog.get_logger()


def hash_responses(responses: list[str]) -> str:
    """Compute SHA-256 hex digest from a list of response strings."""
    combined = "\n".join(responses)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def load_fingerprint_questions(path: str | Path) -> list[str]:
    """Load the 50-question fingerprint set from a JSONL file.

    Each line must be a JSON object with a ``question`` field.
    """
    path = Path(path)
    questions: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                record = json.loads(line)
                questions.append(record["question"])
    return questions


async def compute_fingerprint(
    client: "MetascaleClient",
    fingerprint_path: str | Path,
) -> str:
    """Run the fingerprint set and return the SHA-256 hash.

    Args:
        client: An open ``MetascaleClient`` instance.
        fingerprint_path: Path to the fingerprint JSONL file.

    Returns:
        SHA-256 hex digest of the concatenated responses.
    """
    questions = load_fingerprint_questions(fingerprint_path)
    responses: list[str] = []
    for q in questions:
        resp = await client.call(q)
        responses.append(resp.response_text)
        logger.debug("fingerprint_call", model=client.config.model,
                      question_idx=len(responses))

    fp = hash_responses(responses)
    logger.info(
        "fingerprint_computed",
        model=client.config.model,
        n_questions=len(questions),
        sha256=fp,
    )
    return fp
