import json
from pathlib import Path
import pytest
from roi_codec.config import load_experiment_config
from roi_codec.io import protect_outputs
from scripts import run_experiments

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("key,value", [("crop", 127), ("epochs", True), ("learning_rate", -1),
                                       ("evaluation_gains", [0]), ("variants", [dict(name="../outside")])])
def test_invalid_configuration_is_rejected(tmp_path, key, value):
    config = json.loads((ROOT / "configs/experiments_700.json").read_text())
    config[key] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_experiment_config(path)


def test_guard_requires_explicit_overwrite(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="--overwrite"):
        protect_outputs(tmp_path, ("best.pt",))
    protect_outputs(tmp_path, ("best.pt",), overwrite=True)
    assert (tmp_path / "best.pt").read_bytes() == b"existing"


def test_runner_checks_all_destinations_before_launch(monkeypatch, tmp_path):
    config = json.loads((ROOT / "configs/experiments_700.json").read_text())
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    protected = tmp_path / "outputs/dataset_700/training/roi_gain"
    protected.mkdir(parents=True)
    (protected / "best.pt").write_bytes(b"existing")
    monkeypatch.setattr(run_experiments, "ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(run_experiments.subprocess, "run", lambda *a, **k: calls.append(a))
    with pytest.raises(FileExistsError):
        run_experiments.main(["--config", str(config_path), "--stage", "train"])
    assert calls == []
