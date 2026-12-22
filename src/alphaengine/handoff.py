"""Local, opt-in export of a reference without raw inputs or research prose."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .study import verify_study_mode


def write_reference(source: Path, destination: Path) -> None:
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("seal_version") != 2 or verify_study_mode(raw) != "canonical":
        raise ValueError("A valid version 2 study seal is required.")
    version = raw.get("engine_version")
    trials = raw.get("n_trials")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Invalid engine version.")
    if type(trials) is not int or not 0 <= trials < 2**53:
        raise ValueError("Invalid trial count.")
    body = {
        "schema": "alphaengine.study-reference.v1",
        "content_sha256": raw["content_sha256"].strip().lower(),
        "engine_version": version,
        "n_trials": trials,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    body["sha256"] = hashlib.sha256(canonical).hexdigest()
    with destination.open("x", encoding="utf-8") as out:
        json.dump(body, out, indent=2)
        out.write("\n")
