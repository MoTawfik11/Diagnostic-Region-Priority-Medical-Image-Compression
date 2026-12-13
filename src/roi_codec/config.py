"""Final experiment defaults and validation; no device initialization on import."""
import math
import re
from .io import read_json

DEFAULT_CONFIG = "configs/experiments_700.json"
DEFAULT_MANIFEST = "data/manifests/lidc_700.json"
DEFAULT_RUNS_ROOT = "outputs/dataset_700"
DEFAULT_RESULTS_ROOT = "results/dataset_700"
VARIANTS = ("uniform", "roi_loss", "roi_gain")
EVALUATION_GAINS = (0.5, 1.0, 2.0, 4.0)


def load_experiment_config(path):
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be a JSON object")
    for key in ("width", "latent_channels", "crop", "batch_size", "samples_per_image", "epochs"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["crop"] % 16:
        raise ValueError("crop must be a multiple of 16")
    seed = config.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    for key in ("learning_rate", "lambda", "base_gain"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0.05 <= config["base_gain"] <= 64:
        raise ValueError("base_gain must lie in [0.05,64]")
    gains = config.get("evaluation_gains")
    if not isinstance(gains, list) or not gains or any(
        isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(g) or not 0.05 <= g <= 64 for g in gains
    ):
        raise ValueError("evaluation_gains must contain finite values in [0.05,64]")
    if not isinstance(config.get("manifest"), str) or not config["manifest"]:
        raise ValueError("manifest must be a nonempty path")
    if "output_root" in config and (not isinstance(config["output_root"], str) or not config["output_root"]):
        raise ValueError("output_root must be a nonempty path")
    variants = config.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("variants must be a nonempty list")
    names = set()
    for variant in variants:
        if not isinstance(variant, dict):
            raise ValueError("Each variant must be an object")
        name = variant.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in names:
            raise ValueError("Variant names must be unique simple identifiers")
        names.add(name)
        for key, lower, upper in (("alpha", 0, math.inf), ("roi_ratio", 1, 16)):
            value = variant.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Invalid {key} for variant {name}")
    return config
