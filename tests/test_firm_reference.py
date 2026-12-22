"""Fresh-project screen, verification, and minimum-disclosure export."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from alphaengine.cli import main
from alphaengine.handoff import write_reference


def test_registered_file_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QUANTOS_API_KEY", raising=False)
    source = tmp_path / "prices.csv"
    lines = ["date,AAA,BBB,CCC,DDD,EEE"]
    for i in range(320):
        values = [str(100 + j + i / 20 + math.sin(i / (j + 1))) for j in range(5)]
        lines.append(str(date(2024, 1, 1) + timedelta(days=i)) + "," + ",".join(values))
    source.write_text("\n".join(lines), encoding="utf8")
    assert main(["init", "--name", "sample"]) == 0
    assert main(["data", "add", "prices.csv", "--name", "equities", "--asof-col", "date"]) == 0
    assert main(["run", "screen_universe", "--data", "equities", "--family", "mom_20d"]) == 0
    assert main(["seal", "HEAD", "--reference", "ref.json"]) == 0
    (study,) = (tmp_path / ".alphaengine" / "studies").glob("*.json")
    ref = tmp_path / "ref.json"
    raw = json.loads(study.read_text(encoding="utf8"))
    record = json.loads(ref.read_text(encoding="utf8"))
    assert set(record) == {"schema", "engine_version", "n_trials", "content_sha256", "sha256"}
    assert record["content_sha256"] == raw["content_sha256"]
    with pytest.raises(FileExistsError):
        write_reference(study, ref)
    assert main(["verify", str(study)]) == 0
    assert main(["verify", str(study), "--data", "prices.csv"]) == 0
    source.write_text("\n".join(lines[:-1]), encoding="utf8")
    assert main(["verify", str(study)]) == 1
    assert main(["verify", str(study), "--data", "prices.csv"]) == 1
    raw["n_trials"] += 1
    study.write_text(json.dumps(raw), encoding="utf8")
    with pytest.raises(ValueError):
        write_reference(study, tmp_path / "bad.json")
