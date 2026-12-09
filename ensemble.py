"""Inference with an ensemble of DermaVision networks (used by app.py and eval_ensemble.py).

models/ensemble.json lists the member checkpoints, their weights and the test-time-augmentation
mode. Without that file the ensemble is just the single network models/dermavision_best.pt.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dermavision import eval_transform, grad_cam, load_checkpoint

TTA_VIEWS = {"none": 1, "flips": 4, "dihedral": 8}  # must match ensembling.TTA_VIEWS
TTA_LABELS = {"Off": "none", "Flips (4 views)": "flips", "Full (8 views)": "dihedral"}


def tta_views(x, n):
    """The first n of the 8 flip/rotation views of an image batch [B, 3, H, W] (needs H == W).

    The order is nested: 1 view = original, 4 views = original and the three flips,
    8 views = the full dihedral group. Dermoscopic images have no canonical orientation,
    so every view is a valid image of the same lesion.
    """
    flipped = torch.flip(x, dims=[3])
    views = [x, flipped, torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3]),
             torch.rot90(x, 1, dims=[2, 3]), torch.rot90(x, 3, dims=[2, 3]),
             torch.rot90(flipped, 1, dims=[2, 3]), torch.rot90(flipped, 3, dims=[2, 3])]
    return views[:n]


def load_ensemble(models_dir, device="cpu"):
    """Load every member listed in models/ensemble.json (or the single default network)."""
    models_dir = Path(models_dir)
    spec_path = models_dir / "ensemble.json"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())
        entries, tta, primary = spec["members"], spec.get("tta", "none"), int(spec.get("primary", 0))
    else:
        entries = [{"name": "EfficientNet-B0", "path": "dermavision_best.pt", "weight": 1.0}]
        tta, primary = "none", 0
    if tta not in TTA_VIEWS:
        tta = "none"
    members, class_names = [], None
    for e in entries:
        path = models_dir / e["path"]
        if not path.exists():
            raise FileNotFoundError(f"Ensemble member '{e.get('name', e['path'])}' not found at {path}")
        model, names, img_size = load_checkpoint(path, device)
        if class_names is None:
            class_names = names
        elif names != class_names:
            raise ValueError("All ensemble members must use the same class list.")
        members.append({"name": e.get("name", path.stem), "model": model, "img_size": img_size,
                        "arch": model.arch})
    weights = np.array([float(e.get("weight", 1.0)) for e in entries], dtype=np.float64)
    return {"members": members, "weights": weights / weights.sum(), "tta": tta, "primary": primary,
            "class_names": class_names, "device": device}


def ensemble_analyze(ens, image, tta=None):
    """Weighted-average class probabilities for one PIL image, plus the primary member's features.

    Each member sees the image at its own input size; with test-time augmentation its softmax output is
    averaged over the augmented views first. The pooled feature vector of the primary member (original
    view only) is what the skin-image check compares with the training images.
    Returns (probabilities [K], features [D]) as float64 numpy arrays.
    """
    n_views = TTA_VIEWS[tta or ens["tta"]]
    probs = np.zeros(len(ens["class_names"]), dtype=np.float64)
    feats = None
    with torch.no_grad():
        for i, (m, w) in enumerate(zip(ens["members"], ens["weights"])):
            x = eval_transform(m["img_size"])(image).unsqueeze(0).to(ens["device"])
            batch = torch.cat(tta_views(x, n_views), dim=0)  # [V, 3, H, W]
            pooled = torch.flatten(m["model"].pool(m["model"].forward_features(batch)), 1)
            member_probs = m["model"].head(pooled).softmax(dim=1).mean(dim=0)
            probs += float(w) * member_probs.cpu().numpy().astype(np.float64)
            if i == ens["primary"]:
                feats = pooled[0].cpu().numpy().astype(np.float64)
    return probs, feats


def ensemble_gradcam(ens, image, class_idx, size=224):
    """Grad-CAM map (values 0-1, shape [size, size]) averaged over the members, weighted like the ensemble."""
    total = np.zeros((size, size), dtype=np.float32)
    for m, w in zip(ens["members"], ens["weights"]):
        x = eval_transform(m["img_size"])(image).unsqueeze(0).to(ens["device"])
        cam, _, _ = grad_cam(m["model"], x, class_idx)
        cam = Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)
        total += float(w) * np.asarray(cam, dtype=np.float32) / 255.0
    total -= total.min()
    return total / (total.max() + 1e-8)
