"""Fit the skin-image check for a trained DermaVision model.

Run once after training (for example in Colab, see DermaVision_Gate_Colab.ipynb):
    python fit_gate.py --data_dir /path/to/HAM10000 --ckpt models/dermavision_best.pt --out_dir gate_out

Writes gate.npz (copy it to models/) and gate_report.json to --out_dir.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dermavision import eval_transform, load_checkpoint
from skingate import evaluate_gate, fit_gate, make_synthetic_negatives
from train import HAMDataset, load_metadata, split_by_lesion


class ImageListDataset(Dataset):
    """Wraps a list of PIL images so they go through the same DataLoader as HAM10000."""

    def __init__(self, images, transform):
        self.images, self.transform = images, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i].convert("RGB")), 0


@torch.no_grad()
def extract(model, dataset, device, batch_size, workers):
    """Pooled feature vectors (float64 numpy) and labels for every item in `dataset`."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    feats, labels = [], []
    for x, y in tqdm(loader, leave=False):
        pooled = torch.flatten(model.pool(model.forward_features(x.to(device))), 1)
        feats.append(pooled.cpu().numpy().astype(np.float64))
        labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def load_ood_sets(root, n, seed):
    """Images the check should reject: synthetic ones plus real photos from torchvision datasets."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    sets = {"synthetic": make_synthetic_negatives(n, seed=seed)}
    try:
        from torchvision.datasets import CIFAR10

        ds = CIFAR10(str(root), train=False, download=True)
        sets["cifar10"] = [ds[int(i)][0] for i in rng.choice(len(ds), min(n, len(ds)), replace=False)]
    except Exception as e:  # keep going without this set
        print("CIFAR-10 unavailable:", e)
    try:
        from torchvision.datasets import Flowers102

        ds = Flowers102(str(root), split="test", download=True)
        sets["flowers102"] = [ds[int(i)][0] for i in rng.choice(len(ds), min(n, len(ds)), replace=False)]
    except Exception as e:
        print("Flowers102 unavailable:", e)
    print("Out-of-distribution sets:", {k: len(v) for k, v in sets.items()})
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="folder containing HAM10000_metadata.csv and the images")
    ap.add_argument("--ckpt", default="models/dermavision_best.pt")
    ap.add_argument("--out_dir", default="gate_out")
    ap.add_argument("--seed", type=int, default=42, help="must match the seed used for train.py")
    ap.add_argument("--n_ood", type=int, default=500, help="images per out-of-distribution set")
    ap.add_argument("--shrinkage", type=float, default=None,
                    help="covariance shrinkage; by default the best of a small grid is chosen")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, img_size = load_checkpoint(args.ckpt, device)
    transform = eval_transform(img_size)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | classes: {class_names} | image size: {img_size}")

    # 1) features of the three lesion-level splits (the same split train.py used)
    df = load_metadata(Path(args.data_dir))
    train_df, val_df, test_df = split_by_lesion(df, args.seed)
    feats = {}
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        print(f"Extracting features: {name} ({len(frame)} images)")
        feats[name] = extract(model, HAMDataset(frame, transform), device, args.batch_size, args.workers)

    # 2) images the check should reject
    ood_images = load_ood_sets(out / "ood_downloads", args.n_ood, args.seed)
    ood_feats = {}
    for name, images in ood_images.items():
        print(f"Extracting features: {name}")
        ood_feats[name] = extract(model, ImageListDataset(images, transform), device,
                                  args.batch_size, args.workers)[0]

    # 3) fit the gate, set the limits from validation scores, evaluate on test + out-of-distribution sets
    print("Fitting the gate")
    shrinkages = (args.shrinkage,) if args.shrinkage is not None else (0.01, 0.05, 0.1, 0.3)
    gate, info = fit_gate(feats["train"][0], feats["train"][1], feats["val"][0], ood_feats,
                          len(class_names), shrinkages)
    report = {**info, "image_size": img_size, "n_train": len(train_df), "n_val": len(val_df),
              "n_test": len(test_df), "levels": evaluate_gate(gate, feats["test"][0], ood_feats)}

    names = list(ood_feats)
    print("\nlevel       limit   held-out dermoscopic images accepted | non-skin images rejected: "
          + ", ".join(names))
    for level, r in report["levels"].items():
        rejected = ", ".join(f"{r['rejected'][n]:.1%}" for n in names)
        print(f"{level:9s} {r['limit']:9.1f}   {r['accepted_test_images']:.1%}"
              f"{'':36s}| {rejected}")
    weak = [n for n in names if report["levels"]["Standard"]["rejected"][n] < 0.9]
    if weak:
        print(f"\nNote: the Standard setting rejects fewer than 90% of {weak}. "
              "Try the Strict setting, or send this report to whoever maintains the project.")

    gate.save(out / "gate.npz")
    (out / "gate_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nDone. Copy {out / 'gate.npz'} and {out / 'gate_report.json'} into the models/ folder of the app.")


if __name__ == "__main__":
    main()
