"""Expanded runs must not overwrite the historical model/evaluation directories."""
import json
import os
import sys
import pytest
from scripts import run_experiments


@pytest.mark.parametrize("stage", ["train", "val", "test"])
@pytest.mark.parametrize("custom_root", [None, "outputs/dataset_700"])
def test_runner_honors_run_namespace(monkeypatch, tmp_path, stage, custom_root):
    configuration = dict(manifest="data/manifests/lidc_700.json", seed=42, width=32, latent_channels=48,
                         crop=128, batch_size=32, samples_per_image=4, epochs=100,
                         learning_rate=.001, base_gain=1, **{"lambda": 256},
                         evaluation_gains=[.5, 1, 2, 4], variants=[dict(name="uniform", alpha=0, roi_ratio=1)])
    if custom_root:
        configuration["output_root"] = custom_root
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(configuration), encoding="utf-8")
    monkeypatch.setattr(run_experiments, "ROOT", tmp_path)
    calls = []
    environments = []
    monkeypatch.setattr(run_experiments.subprocess, "run", lambda command, **kwargs: (calls.append(command), environments.append(kwargs["env"])))
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--config", str(config_path), "--stage", stage])
    run_experiments.main()
    assert len(calls) == 1
    assert environments[0]["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "src")
    command = calls[0]
    expected_root = custom_root or "outputs"
    folder = "training" if stage == "train" else stage
    assert command[command.index("--output") + 1] == f"{expected_root}/{folder}/uniform"
    assert command[command.index("--manifest") + 1] == configuration["manifest"]
    if stage != "train":
        assert command[command.index("--checkpoint") + 1] == f"{expected_root}/training/uniform/best.pt"
