"""Seeded crop training; no validation/test samples enter the optimizer."""
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .data import read_manifest, load_pair
from .model import ROICodec
from .losses import weighted_mse
from .io import write_csv, write_json, protect_outputs, sha256


class CropDataset(Dataset):
    def __init__(self, root, rows, crop, samples_per_image=4):
        self.pairs = [load_pair(root, row) for row in rows]
        self.crop = crop
        self.samples_per_image = samples_per_image

    def __len__(self):
        return len(self.pairs) * self.samples_per_image

    def __getitem__(self, index):
        image, mask = self.pairs[index % len(self.pairs)]
        h, w = image.shape
        size = self.crop
        if min(h, w) < size:
            raise ValueError("Training crop is larger than an input")
        if random.random() < 0.5 and mask.any():
            yy, xx = np.nonzero(mask)
            point = random.randrange(len(yy))
            top = int(np.clip(yy[point] - random.randrange(size), 0, h - size))
            left = int(np.clip(xx[point] - random.randrange(size), 0, w - size))
        else:
            top, left = random.randrange(h - size + 1), random.randrange(w - size + 1)
        x = image[top:top + size, left:left + size].astype(np.float32) / 255
        m = mask[top:top + size, left:left + size].astype(np.float32)
        # Flip both arrays together, after splitting subjects and before conversion.
        if random.random() < 0.5:
            x, m = x[:, ::-1], m[:, ::-1]
        return torch.from_numpy(x.copy())[None], torch.from_numpy(m.copy())[None]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def train(args):
    output = Path(args.output)
    protect_outputs(output, ("best.pt", "last.pt", "history.csv", "config.json"),
                    overwrite=getattr(args, "overwrite", False))
    set_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root, rows, _ = read_manifest(args.manifest, "train")
    _, validation_rows, _ = read_manifest(args.manifest, "val")
    device = torch.device(args.device)
    model = ROICodec(args.width, args.latent_channels).to(device)
    dataset = CropDataset(root, rows, args.crop, args.samples_per_image)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    configuration = {key: value for key, value in vars(args).items() if not callable(value)}
    configuration["manifest_sha256"] = sha256(args.manifest)
    write_json(output / "config.json", configuration)
    validation = [load_pair(root, row) for row in validation_rows]
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        losses, rates, distortions = [], [], []
        for x, mask in loader:
            x, mask = x.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            result = model(x, mask, args.base_gain, args.roi_ratio)
            distortion = weighted_mse(result["reconstruction"], x, mask, args.alpha)
            loss = result["estimated_bpp"] + args.lmbda * distortion
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            rates.append(result["estimated_bpp"].item())
            distortions.append(distortion.item())
        model.eval()
        scores = []
        with torch.no_grad():
            for image, mask in validation:
                x = torch.from_numpy(image.astype(np.float32) / 255)[None, None].to(device)
                m = torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
                result = model(x, m, args.base_gain, args.roi_ratio)
                distortion = weighted_mse(result["reconstruction"], x, m, args.alpha)
                scores.append((result["estimated_bpp"] + args.lmbda * distortion).item())
        record = dict(epoch=epoch, train_loss=float(np.mean(losses)), train_estimated_bpp=float(np.mean(rates)),
                      train_weighted_mse=float(np.mean(distortions)), val_loss=float(np.mean(scores)),
                      seconds=time.perf_counter() - start)
        history.append(record)
        checkpoint = dict(model_config=model.config, state_dict=model.state_dict(), training_config=configuration,
                          epoch=epoch, validation_loss=record["val_loss"])
        if record["val_loss"] < best:
            best = record["val_loss"]
            torch.save(checkpoint, output / "best.pt")
        torch.save(checkpoint, output / "last.pt")
        write_csv(output / "history.csv", history)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(json.dumps(record), flush=True)
    print(f"Best validation loss: {best:.6f}; checkpoint: {output / 'best.pt'}", flush=True)
