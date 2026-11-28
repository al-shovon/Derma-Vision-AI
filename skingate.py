"""Skin-image check: does an upload look like the dermoscopic images the model was trained on?

Two stages, both independent of PyTorch (numpy and Pillow only):

1. quality_check(): rejects images that are tiny or blank.
2. SkinImageGate: a Mahalanobis-distance out-of-distribution test on the classifier's pooled
   features (Lee et al., NeurIPS 2018). Class means and one shared covariance are fitted on the
   training images; an upload is accepted only if it is close enough to at least one class mean.
   The limits are chosen so that a fixed share of held-out dermoscopic images passes.
"""
import numpy as np
from PIL import Image, ImageDraw

MIN_SIDE = 64  # pixels; images with a shorter side are rejected outright
MIN_STD = 6.0  # grey-level standard deviation (0-255); flatter images count as blank

# Share of held-out dermoscopic (in-distribution) images that each strictness level should accept.
ACCEPT_RATES = {"Lenient": 0.995, "Standard": 0.99, "Strict": 0.95}


def quality_check(image):
    """Cheap sanity test for a PIL image. Returns (ok, reason)."""
    w, h = image.size
    if min(w, h) < MIN_SIDE:
        return False, f"The image is too small ({w} x {h} px)."
    grey = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32)
    if float(grey.std()) < MIN_STD:
        return False, "The image is blank or a single flat colour."
    return True, ""


def fit_gaussians(feats, labels, num_classes, shrinkage=0.1):
    """Per-class means and one shared, shrunk precision matrix (float64)."""
    feats = np.asarray(feats, dtype=np.float64)
    labels = np.asarray(labels)
    for c in range(num_classes):
        if not np.any(labels == c):
            raise ValueError(f"No training features for class {c}")
    means = np.stack([feats[labels == c].mean(axis=0) for c in range(num_classes)])
    centred = feats - means[labels]
    cov = centred.T @ centred / len(feats)
    d = cov.shape[0]
    cov = (1.0 - shrinkage) * cov + shrinkage * (np.trace(cov) / d) * np.eye(d)
    return means, np.linalg.inv(cov)


def mahalanobis_scores(feats, means, precision, chunk=256):
    """Squared Mahalanobis distance from each row of `feats` to its nearest class mean."""
    feats = np.atleast_2d(np.asarray(feats, dtype=np.float64))
    out = np.empty(len(feats))
    for i in range(0, len(feats), chunk):
        diff = feats[i:i + chunk, None, :] - means[None, :, :]  # [n, classes, dims]
        out[i:i + chunk] = (((diff @ precision) * diff).sum(axis=-1)).min(axis=1)
    return out


class SkinImageGate:
    """Holds the fitted class Gaussians and the distance limit of each strictness level."""

    def __init__(self, means, precision, thresholds):
        # Round to float32 (the storage format) so fitting and serving behave identically.
        self.means = np.asarray(means, dtype=np.float32).astype(np.float64)
        self.precision = np.asarray(precision, dtype=np.float32).astype(np.float64)
        self.thresholds = {k: float(v) for k, v in thresholds.items()}

    def score(self, feats):
        return mahalanobis_scores(feats, self.means, self.precision)

    def check(self, feat, level="Standard"):
        """Return (accepted, score, limit) for one feature vector."""
        score = float(self.score(feat)[0])
        limit = self.thresholds[level]
        return score <= limit, score, limit

    def save(self, path):
        np.savez_compressed(
            path,
            means=self.means.astype(np.float32),
            precision=self.precision.astype(np.float32),
            levels=np.array(list(self.thresholds)),
            limits=np.array(list(self.thresholds.values()), dtype=np.float64),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            thresholds = dict(zip(z["levels"].tolist(), z["limits"].tolist()))
            return cls(z["means"], z["precision"], thresholds)


def fit_gate(train_feats, train_labels, val_feats, ood_feats, num_classes,
             shrinkages=(0.01, 0.05, 0.1, 0.3)):
    """Fit the gate, choosing the covariance shrinkage with the best mean AUROC against the
    out-of-distribution sets, then set one distance limit per strictness level from the
    validation scores. Returns (gate, info)."""
    from sklearn.metrics import roc_auc_score

    if not ood_feats:
        shrinkages = (0.1,)
    best = None
    for lam in shrinkages:
        means, precision = fit_gaussians(train_feats, train_labels, num_classes, lam)
        gate = SkinImageGate(means, precision, {})
        val_scores = gate.score(val_feats)
        aucs = {}
        for name, feats in ood_feats.items():
            ood_scores = gate.score(feats)
            y = np.r_[np.zeros(len(val_scores)), np.ones(len(ood_scores))]
            aucs[name] = float(roc_auc_score(y, np.r_[val_scores, ood_scores]))
        mean_auc = float(np.mean(list(aucs.values()))) if aucs else 0.0
        print(f"  shrinkage {lam}: mean AUROC vs out-of-distribution sets = {mean_auc:.4f}  {aucs}")
        if best is None or mean_auc > best[0]:
            best = (mean_auc, lam, gate, aucs, val_scores)
    _, lam, gate, aucs, val_scores = best
    gate.thresholds = {level: float(np.quantile(val_scores, rate)) for level, rate in ACCEPT_RATES.items()}
    return gate, {"shrinkage": lam, "auroc_vs_ood": aucs}


def evaluate_gate(gate, test_feats, ood_feats):
    """Acceptance of held-out dermoscopic images and rejection of each out-of-distribution set."""
    test_scores = gate.score(test_feats)
    ood_scores = {name: gate.score(f) for name, f in ood_feats.items()}
    return {
        level: {
            "limit": limit,
            "accepted_test_images": float((test_scores <= limit).mean()),
            "rejected": {name: float((s > limit).mean()) for name, s in ood_scores.items()},
        }
        for level, limit in gate.thresholds.items()
    }


def make_synthetic_negatives(n=200, size=224, seed=0):
    """Easy negatives a user might upload by mistake: noise, gradients, shapes, text pages."""
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        kind = i % 5
        if kind == 0:  # colour noise
            arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        elif kind == 1:  # smooth colour clouds
            small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            arr = np.asarray(Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC))
        elif kind == 2:  # gradients
            ramp = np.linspace(0, 255, size, dtype=np.float32)
            horiz = np.tile(ramp, (size, 1))
            channels = [horiz if rng.random() < 0.5 else horiz.T for _ in range(3)]
            arr = np.stack([c * rng.uniform(0.3, 1.0) for c in channels], axis=-1).astype(np.uint8)
        elif kind == 3:  # coloured rectangles on a plain background
            img = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(0, 256, 3)))
            draw = ImageDraw.Draw(img)
            for _ in range(8):
                x0, y0 = (int(v) for v in rng.integers(0, size - 20, 2))
                x1, y1 = x0 + int(rng.integers(10, size // 2)), y0 + int(rng.integers(10, size // 2))
                draw.rectangle([x0, y0, x1, y1], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
            arr = np.asarray(img)
        else:  # document-like page with lines of text
            img = Image.new("RGB", (size, size), "white")
            draw = ImageDraw.Draw(img)
            for row in range(10, size - 10, 14):
                draw.text((8, row), "The quick brown fox jumps over the lazy dog", fill="black")
            arr = np.asarray(img)
        images.append(Image.fromarray(arr))
    return images
