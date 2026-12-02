"""Artifact helpers shared by the command line and offline replays."""
import hashlib
import json


def file_sha256(path):
    """Return the SHA-256 digest without loading the whole file into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
