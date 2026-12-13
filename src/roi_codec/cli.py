import argparse
from pathlib import Path
from .config import EVALUATION_GAINS


def main(argv=None):
    parser = argparse.ArgumentParser(description="ROI-aware learned compression research tools")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Check data integrity and create mask contact sheet")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--output", required=True)
    baseline = commands.add_parser("baseline", help="Measure JPEG2000 at requested total rates")
    baseline.add_argument("--manifest", required=True)
    baseline.add_argument("--split", choices=["train", "val", "test"], default="val")
    baseline.add_argument("--rates", nargs="+", type=float, default=[0.125, 0.25, 0.5, 1.0])
    baseline.add_argument("--output", required=True)
    baseline.add_argument("--save-bitstreams", action="store_true")
    train = commands.add_parser("train", help="Train only on manifest training subjects")
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cpu", help="CPU by default; choose cuda explicitly for training")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--crop", type=int, default=128)
    train.add_argument("--samples-per-image", type=int, default=4)
    train.add_argument("--width", type=int, default=32)
    train.add_argument("--latent-channels", type=int, default=48)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--lmbda", type=float, default=256)
    train.add_argument("--alpha", type=float, default=32)
    train.add_argument("--base-gain", type=float, default=1.0)
    train.add_argument("--roi-ratio", type=float, default=4.0)
    train.add_argument("--seed", type=int, default=42)
    compare = commands.add_parser("compare", help="Measure learned files versus rate-matched JPEG2000")
    compare.add_argument("--manifest", required=True)
    compare.add_argument("--checkpoint", required=True)
    compare.add_argument("--split", choices=["train", "val", "test"], default="val")
    compare.add_argument("--gains", type=float, nargs="+", default=list(EVALUATION_GAINS))
    compare.add_argument("--roi-ratio", type=float)
    compare.add_argument("--label", default="roi_learned")
    compare.add_argument("--device", default="cpu", help="CPU by default; choose cuda explicitly if needed")
    compare.add_argument("--output", required=True)
    compare.add_argument("--save-bitstreams", action="store_true")
    encode = commands.add_parser("encode", help="Encode uint8 image and optional allocation mask")
    encode.add_argument("--checkpoint", required=True)
    encode.add_argument("--image", required=True)
    encode.add_argument("--mask")
    encode.add_argument("--gain", type=float, default=1)
    encode.add_argument("--roi-ratio", type=float, default=4)
    encode.add_argument("--output", required=True)
    decode = commands.add_parser("decode", help="Decode with stream and shared checkpoint only")
    decode.add_argument("--checkpoint", required=True)
    decode.add_argument("--input", required=True)
    decode.add_argument("--output", required=True)
    for command in (train, compare, baseline):
        command.add_argument("--overwrite", action="store_true", help="Explicitly replace existing run records")
    args = parser.parse_args(argv)
    import torch
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1 or args.samples_per_image < 1 or args.crop < 16 or args.crop % 16 or args.alpha < 0 or args.lmbda <= 0:
            parser.error("Invalid training parameters (crop must be a positive multiple of 16)")
        from .training import train as execute
        execute(args)
    elif args.command in ("audit", "baseline", "compare"):
        from . import experiments
        with torch.no_grad():
            getattr(experiments, args.command)(args)
    elif args.command == "encode":
        import numpy as np
        from PIL import Image
        from .bitstream import load_checkpoint, compress
        model, _ = load_checkpoint(args.checkpoint)
        with Image.open(args.image) as source:
            image = np.asarray(source.convert("L"), dtype=np.float32) / 255
        mask = np.zeros_like(image)
        if args.mask:
            with Image.open(args.mask) as source:
                mask = np.asarray(source.convert("L")) > 0
        if args.roi_ratio != 1 and args.mask is None:
            parser.error("ROI coding requires --mask; use --roi-ratio 1 for uniform coding")
        payload, sizes = compress(model, torch.from_numpy(image)[None, None],
                                  torch.from_numpy(mask.astype(np.float32))[None, None], args.gain, args.roi_ratio)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_bytes(payload)
        print(sizes)
    elif args.command == "decode":
        import numpy as np
        from PIL import Image
        from .bitstream import load_checkpoint, decompress
        model, _ = load_checkpoint(args.checkpoint)
        result = decompress(model, Path(args.input).read_bytes())[0, 0].cpu().numpy()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.rint(result * 255).clip(0, 255).astype(np.uint8)).save(args.output)


if __name__ == "__main__":
    main()
