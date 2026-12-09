"""Evaluate trained DermaVision networks and combine them into an ensemble.

Run it once the member networks are trained (see DermaVision_Ensemble_Colab.ipynb):
    python eval_ensemble.py --data_dir /path/to/HAM10000 --out_dir ensemble_out
        --member EfficientNet-B0=models/dermavision_best.pt
        --member DenseNet-121=/path/to/densenet121/dermavision_best.pt
(one command; line breaks added here for readability)

The FIRST --member is the primary network: the input check (gate.npz) was fitted on its features.
The test-time-augmentation mode and the member weights are chosen on the validation split only;
the test split is used once, to report the results.

Writes to --out_dir: ensemble.json, ensemble/<member>.pt, ensemble_metrics.json,
ensemble_comparison.png and ensemble_confusion_matrix.png. Copy them into the models/ folder of the app.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from dermavision import eval_transform, load_checkpoint
from ensemble import tta_views
from ensembling import TTA_ORDER, combine, run_selection, tta_probs
from train import HAMDataset, load_metadata, plot_confusion, split_by_lesion


@torch.no_grad()
def view_probs(model, dataset, device, batch_size, workers, n_views=8):
    """Softmax probabilities of the first n_views flip/rotation views of every image.

    Returns (probabilities [n_views, N, K], labels [N]).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    model.eval()
    per_view = [[] for _ in range(n_views)]
    labels = []
    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        for v, xv in enumerate(tta_views(x, n_views)):
            per_view[v].append(model(xv).softmax(dim=1).cpu().numpy().astype(np.float64))
        labels.append(y.numpy())
    return np.stack([np.concatenate(p) for p in per_view]), np.concatenate(labels)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def plot_comparison(result, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(names) + ["Ensemble"]
    rows = [result["members"][n]["test"] for n in names] + [result["chosen"]["test"]]
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1")]
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, (key, title) in enumerate(metrics):
        xs = np.arange(len(labels)) + j * width
        vals = [r[key] for r in rows]
        ax.bar(xs, vals, width, label=title)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(np.arange(len(labels)) + width)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Single networks and the ensemble on the test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_summary(result, names):
    c = result["chosen"]
    print("\n" + "=" * 78)
    print(f"{'Test set (' + str(c['test']['n_test_images']) + ' images)':34s}{'accuracy':>10s}{'bal. acc.':>11s}{'macro-F1':>10s}{'macro-AUC':>11s}")
    for n in names:
        t = result["members"][n]["test"]
        print(f"{n:34s}{t['accuracy']:10.3f}{t['balanced_accuracy']:11.3f}{t['macro_f1']:10.3f}{t['macro_auc_ovr']:11.3f}")
    for mode in TTA_ORDER:
        t = result["equal_weights_by_tta"][mode]
        print(f"{'Ensemble, equal weights, TTA ' + mode:34s}{t['accuracy']:10.3f}{t['balanced_accuracy']:11.3f}{t['macro_f1']:10.3f}{t['macro_auc_ovr']:11.3f}")
    t = c["test"]
    print(f"{'CHOSEN ensemble (TTA ' + c['tta'] + ')':34s}{t['accuracy']:10.3f}{t['balanced_accuracy']:11.3f}{t['macro_f1']:10.3f}{t['macro_auc_ovr']:11.3f}")
    print("=" * 78)
    print("Chosen on the validation split: TTA =", c["tta"], "| weights =",
          {n: round(w, 2) for n, w in c["weights"].items()}, "| validation macro-F1 =", round(c["val_macro_f1"], 3))
    best_single = max(result["members"][n]["test"]["macro_f1"] for n in names)
    print(f"Ensemble macro-F1 minus best single network: {t['macro_f1'] - best_single:+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="folder containing HAM10000_metadata.csv and the images")
    ap.add_argument("--member", action="append", required=True, metavar="NAME=PATH",
                    help="a trained network, repeated once per member; the first is the primary network")
    ap.add_argument("--out_dir", default="ensemble_out")
    ap.add_argument("--seed", type=int, default=42, help="must match the seed used for train.py")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--step", type=float, default=0.1, help="grid step of the member-weight search")
    args = ap.parse_args()

    members = []
    for spec in args.member:
        name, _, path = spec.partition("=")
        if not name.strip() or not path.strip():
            ap.error(f"--member must look like NAME=PATH, got '{spec}'")
        members.append((name.strip(), Path(path.strip())))
    names = [n for n, _ in members]
    if len(members) < 2:
        ap.error("give at least two --member entries")
    if len(set(names)) != len(names):
        ap.error("member names must be unique")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    (out / "ensemble").mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # the same lesion-level split that train.py used
    df = load_metadata(Path(args.data_dir))
    _, val_df, test_df = split_by_lesion(df, args.seed)
    print(f"validation: {len(val_df)} images | test: {len(test_df)} images")

    info, val_views, test_views = [], [], []
    class_names, y_val, y_test = None, None, None
    for name, path in members:
        model, member_classes, img_size = load_checkpoint(path, device)
        if class_names is None:
            class_names = member_classes
        elif member_classes != class_names:
            raise ValueError(f"{name} uses a different class list")
        print(f"\n{name}: {model.arch}, input size {img_size} - predicting 8 views per image")
        transform = eval_transform(img_size)
        pv, yv = view_probs(model, HAMDataset(val_df, transform), device, args.batch_size, args.workers)
        pt, yt = view_probs(model, HAMDataset(test_df, transform), device, args.batch_size, args.workers)
        if y_val is None:
            y_val, y_test = yv, yt
        elif not (np.array_equal(yv, y_val) and np.array_equal(yt, y_test)):
            raise ValueError("Members disagree on the order of the images; use the same --seed for all.")
        val_views.append(pv)
        test_views.append(pt)
        info.append({"name": name, "path": path, "arch": model.arch, "img_size": img_size})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = run_selection(val_views, y_val, test_views, y_test, names, class_names, step=args.step)
    chosen = result["chosen"]
    print_summary(result, names)

    # files for the app
    entries = []
    for m in info:
        dst = out / "ensemble" / f"{slug(m['name'])}.pt"
        shutil.copy(m["path"], dst)
        entries.append({"name": m["name"], "path": f"ensemble/{dst.name}", "arch": m["arch"],
                        "img_size": m["img_size"], "weight": round(chosen["weights"][m["name"]], 4)})
    spec = {"class_names": class_names, "tta": chosen["tta"], "primary": 0, "members": entries}
    (out / "ensemble.json").write_text(json.dumps(spec, indent=2))
    (out / "ensemble_metrics.json").write_text(json.dumps(result, indent=2))
    probs = combine([tta_probs(v, chosen["tta"]) for v in test_views], [chosen["weights"][n] for n in names])
    plot_confusion(confusion_matrix(y_test, probs.argmax(axis=1), labels=list(range(len(class_names)))),
                   out / "ensemble_confusion_matrix.png")
    plot_comparison(result, names, out / "ensemble_comparison.png")
    print(f"\nDone. Copy everything in '{out}' into the models/ folder of the app "
          f"(ensemble.json, ensemble/, ensemble_metrics.json and the two figures).")


if __name__ == "__main__":
    main()
