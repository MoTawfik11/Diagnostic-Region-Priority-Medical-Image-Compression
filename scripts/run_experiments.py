"""Sequential experiment runner; independent runs remain explicit and logged."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roi_codec.config import DEFAULT_CONFIG, load_experiment_config
from roi_codec.io import protect_outputs, source_environment


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=["train", "val", "test", "ablation"], required=True)
    parser.add_argument("--variant", choices=["all", "uniform", "roi_loss", "roi_gain"], default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-root", help="Write a separate reproduction run here")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = load_experiment_config(ROOT / args.config)
    run_root = args.output_root or config.get("output_root", "outputs")
    variants = [v for v in config["variants"] if args.variant == "all" or v["name"] == args.variant]
    if not variants:
        parser.error("Selected variant is absent from this configuration")
    # Check every destination before starting any subprocess.
    if args.stage == "ablation":
        if not any(v["name"] == "roi_gain" for v in variants):
            parser.error("The allocation-ratio ablation requires roi_gain")
        destinations = [f"ablation/ratio_{ratio}" for ratio in (1, 2, 4)]
    else:
        stage_folder = "training" if args.stage == "train" else args.stage
        destinations = [f"{stage_folder}/{v['name']}" for v in variants]
    markers = ("best.pt", "history.csv", "config.json") if args.stage == "train" else ("per_image.csv", "summary.csv", "bitstreams")
    for destination in destinations:
        protect_outputs(ROOT / run_root / destination, markers, overwrite=args.overwrite)

    def execute(command):
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run([sys.executable, "-m", "roi_codec.cli", *command], cwd=ROOT, check=True, env=source_environment(ROOT))

    for variant in variants:
        name = variant["name"]
        checkpoint = f"{run_root}/training/{name}/best.pt"
        if args.stage == "train":
            command = ["train", "--manifest", config["manifest"], "--output", f"{run_root}/training/{name}",
                       "--alpha", str(variant["alpha"]), "--roi-ratio", str(variant["roi_ratio"]),
                       "--lmbda", str(config["lambda"]), "--device", args.device]
            for key in ("seed", "width", "latent_channels", "crop", "batch_size", "samples_per_image", "epochs", "learning_rate", "base_gain"):
                command += ["--" + key.replace("_", "-"), str(config[key])]
        elif args.stage == "ablation":
            if name != "roi_gain":
                continue
            for ratio in (1, 2, 4):
                command = ["compare", "--manifest", config["manifest"], "--checkpoint", checkpoint,
                           "--split", "val", "--device", args.device, "--roi-ratio", str(ratio),
                           "--label", f"gain_ratio_{ratio}", "--output", f"{run_root}/ablation/ratio_{ratio}",
                           "--gains", *map(str, config["evaluation_gains"])]
                execute(command)
            continue
        else:
            command = ["compare", "--manifest", config["manifest"], "--checkpoint", checkpoint,
                       "--split", args.stage, "--device", args.device, "--label", name,
                       "--output", f"{run_root}/{args.stage}/{name}", "--save-bitstreams",
                       "--gains", *map(str, config["evaluation_gains"])]
        print("Starting", args.stage, name, flush=True)
        execute(command)


if __name__ == "__main__":
    main()
