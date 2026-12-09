"""Ensemble selection and evaluation (numpy and scikit-learn only, no PyTorch).

Every ensemble member contributes an array of class probabilities of shape [V, N, K]:
V test-time-augmentation views (the first 1, 4 or 8 of the 8 flip/rotation views),
N images and K classes. All choices (augmentation mode, member weights) are made on the
validation split only; the test split is used once, to report the results.
"""
import numpy as np

TTA_VIEWS = {"none": 1, "flips": 4, "dihedral": 8}  # number of views used by each mode
TTA_ORDER = ["none", "flips", "dihedral"]  # from cheapest to most expensive


def tta_probs(views, mode):
    """Average the first TTA_VIEWS[mode] views. views: [V, N, K] -> [N, K]."""
    return np.asarray(views, dtype=np.float64)[:TTA_VIEWS[mode]].mean(axis=0)


def combine(member_probs, weights=None):
    """Weighted average of per-member probabilities (each [N, K]); weights are normalised to sum to 1."""
    stack = np.stack([np.asarray(p, dtype=np.float64) for p in member_probs])
    w = np.ones(len(stack)) if weights is None else np.asarray(weights, dtype=np.float64)
    return np.tensordot(w / w.sum(), stack, axes=1)


def score(y_true, probs, class_names):
    """Metrics in the same layout as the metrics.json that train.py writes."""
    from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score, roc_auc_score

    labels = list(range(len(class_names)))
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(axis=1)
    try:
        auc = float(roc_auc_score(y_true, probs / probs.sum(axis=1, keepdims=True),
                                  multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        auc = float("nan")
    report = classification_report(y_true, pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float((pred == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=labels, zero_division=0)),
        "macro_auc_ovr": auc,
        "per_class": {c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for c in class_names},
    }


def macro_f1(y_true, probs, n_classes):
    from sklearn.metrics import f1_score

    return float(f1_score(np.asarray(y_true), np.asarray(probs).argmax(axis=1), average="macro",
                          labels=list(range(n_classes)), zero_division=0))


def weight_grid(n, step=0.1):
    """All non-negative weight vectors with n entries that are multiples of `step` and sum to 1."""
    units = int(round(1.0 / step))

    def rec(k, left):
        if k == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in rec(k - 1, left - i):
                yield (i,) + rest

    return [np.array(c, dtype=np.float64) / units for c in rec(n, units)]


def select_config(val_views, y_val, n_classes, step=0.1, min_gain=0.002):
    """Choose the TTA mode and the member weights from validation data only.

    Starts from equal weights and no augmentation. A more expensive TTA mode, or non-equal weights,
    is adopted only if it raises the validation macro-F1 by at least `min_gain`, which guards against
    fitting noise in a validation set of about 1,500 images.
    Returns (tta_mode, weights, validation macro-F1).
    """
    n = len(val_views)
    equal = np.ones(n) / n
    best_mode, best_f1 = None, None
    for mode in TTA_ORDER:
        f1 = macro_f1(y_val, combine([tta_probs(v, mode) for v in val_views], equal), n_classes)
        if best_f1 is None or f1 >= best_f1 + min_gain:
            best_mode, best_f1 = mode, f1
    member_probs = [tta_probs(v, best_mode) for v in val_views]
    f1_star, w_star = max(((macro_f1(y_val, combine(member_probs, w), n_classes), w)
                           for w in weight_grid(n, step)), key=lambda t: t[0])
    if f1_star >= best_f1 + min_gain:
        return best_mode, w_star, f1_star
    return best_mode, equal, best_f1


def run_selection(val_views, y_val, test_views, y_test, names, class_names, step=0.1, min_gain=0.002):
    """Pick the configuration on validation data, then evaluate everything once on the test data.

    val_views / test_views: one [V, N, K] array per member, in the order of `names`.
    """
    n_classes = len(class_names)
    mode, weights, val_f1 = select_config(val_views, y_val, n_classes, step, min_gain)
    equal = np.ones(len(names)) / len(names)

    def ens(views, w, m):
        return combine([tta_probs(v, m) for v in views], w)

    chosen_test = score(y_test, ens(test_views, weights, mode), class_names)
    chosen_test["n_test_images"] = int(len(y_test))
    result = {
        "chosen": {
            "tta": mode,
            "weights": {n: float(w) for n, w in zip(names, weights)},
            "val_macro_f1": float(val_f1),
            "val": score(y_val, ens(val_views, weights, mode), class_names),
            "test": chosen_test,
        },
        # the chosen weights at each augmentation mode, and equal weights at each mode (test split)
        "chosen_weights_by_tta": {m: score(y_test, ens(test_views, weights, m), class_names) for m in TTA_ORDER},
        "equal_weights_by_tta": {m: score(y_test, ens(test_views, equal, m), class_names) for m in TTA_ORDER},
        "members": {},
    }
    for n, v_val, v_test in zip(names, val_views, test_views):
        result["members"][n] = {
            "val": score(y_val, tta_probs(v_val, "none"), class_names),
            "test": score(y_test, tta_probs(v_test, "none"), class_names),
            "test_with_chosen_tta": score(y_test, tta_probs(v_test, mode), class_names),
        }
    return result
