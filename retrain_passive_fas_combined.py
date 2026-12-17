import os
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Any
import cv2
import numpy as np
from src.passive_fas_model import PassiveFASModel

EXTERNAL_DIR = Path("data/external_fas_dataset")
LOCAL_DIR = Path("data/processed_dataset")
WEIGHTS_PATH = Path("models/passive_fas_weights.npz")
CONFIG_PATH = Path("models/passive_fas_config.json")
BACKUP_DIR = Path("models/backup_phase3")
REPORT_PATH = Path("logs/phase5_combined_fas_evaluation.json")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42
LOCAL_TRAIN_UPWEIGHT = 3  # Emphasize local webcam domain alongside external faces


def backup_existing_model() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for src in (WEIGHTS_PATH, CONFIG_PATH):
        dst = BACKUP_DIR / src.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[BACKUP] Saved original {src.name} -> {dst}")


def load_features_from_split(
    model: PassiveFASModel,
    split_dir: Path,
    source_tag: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads images from split_dir where subfolder 'live' -> 1.0 and any 'spoof*' -> 0.0.
    Uses PassiveFASModel.extract_feature_vector() for exact inference parity.
    """
    if not split_dir.exists():
        return np.empty((0, 36), dtype=np.float32), np.empty((0, 1), dtype=np.float32)

    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        name = cls_dir.name.lower()
        if name == "live":
            label = 1.0
        elif "spoof" in name or "fake" in name or "attack" in name or "not_live" in name:
            label = 0.0
        else:
            continue

        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            feat = np.asarray(model.extract_feature_vector(img), dtype=np.float32).reshape(-1)
            if feat.shape[0] != 36 or not np.all(np.isfinite(feat)):
                continue
            X_list.append(feat)
            y_list.append(label)

    if not X_list:
        return np.empty((0, 36), dtype=np.float32), np.empty((0, 1), dtype=np.float32)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32).reshape(-1, 1)
    live_n = int(np.sum(y == 1.0))
    spoof_n = int(np.sum(y == 0.0))
    print(f"  [{source_tag}:{split_dir.name}] Loaded {len(y)} samples (live={live_n}, spoof={spoof_n})")
    return X, y


def forward_pass(
    X_norm: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z1 = X_norm @ W1 + b1
    a1 = np.maximum(0.0, z1)
    z2 = np.clip(a1 @ W2 + b2, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z2))
    return z1, a1, probs


def bce_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-7
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def compute_iso_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    yt = y_true.reshape(-1) >= 0.5
    yp = y_prob.reshape(-1) >= threshold

    tp = int(np.sum(yt & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fp = int(np.sum((~yt) & yp))   # Spoof wrongly accepted as Live
    fn = int(np.sum(yt & (~yp)))   # Live wrongly rejected as Spoof

    total_spoof = tn + fp
    total_live = tp + fn
    apcer = (fp / total_spoof) if total_spoof > 0 else 0.0
    bpcer = (fn / total_live) if total_live > 0 else 0.0
    acer = 0.5 * (apcer + bpcer)
    acc = (tp + tn) / max(1, len(yt))

    return {
        "samples": int(len(yt)),
        "live_samples": total_live,
        "spoof_samples": total_spoof,
        "threshold": round(float(threshold), 4),
        "Accuracy": round(float(acc), 4),
        "APCER": round(float(apcer), 4),
        "BPCER": round(float(bpcer), 4),
        "ACER": round(float(acer), 4),
        "confusion_matrix": {"TP_live": tp, "TN_spoof": tn, "FP_spoof_accepted": fp, "FN_live_rejected": fn},
    }


def train_two_stage_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int = 24,
    batch_size: int = 32,
    epochs_stage1: int = 25,
    epochs_finetune: int = 90,
    lr_stage1: float = 0.015,
    lr_finetune: float = 0.005,
    l2_reg: float = 1e-4,
) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n_samples, input_dim = X_train.shape

    # Fit standardization strictly on training split
    feat_mean = np.mean(X_train, axis=0, keepdims=True).astype(np.float32)
    feat_std = np.std(X_train, axis=0, keepdims=True).astype(np.float32)
    feat_std = np.where(feat_std < 1e-6, 1.0, feat_std).astype(np.float32)

    Xtr = (X_train - feat_mean) / feat_std
    Xva = (X_val - feat_mean) / feat_std

    # He initialization for ReLU hidden layer, Xavier for output layer
    W1 = (rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))).astype(np.float32)
    b1 = np.zeros((1, hidden_dim), dtype=np.float32)
    W2 = (rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1))).astype(np.float32)
    b2 = np.zeros((1, 1), dtype=np.float32)

    # Adam state
    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_val_loss = float("inf")
    best_weights = {k: val.copy() for k, val in params.items()}

    def run_stage(stage_name: str, epochs: int, lr: float, freeze_hidden: bool) -> None:
        nonlocal step, best_val_loss, best_weights
        for epoch in range(1, epochs + 1):
            idx = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                b_idx = idx[start:start + batch_size]
                xb = Xtr[b_idx]
                yb = y_train[b_idx]
                bs = float(len(b_idx))

                z1, a1, probs = forward_pass(xb, params["W1"], params["b1"], params["W2"], params["b2"])
                dz2 = (probs - yb) / bs
                dW2 = (a1.T @ dz2) + l2_reg * params["W2"]
                db2 = np.sum(dz2, axis=0, keepdims=True)

                grads = {"W2": dW2, "b2": db2}
                if not freeze_hidden:
                    da1 = dz2 @ params["W2"].T
                    dz1 = da1 * (z1 > 0.0).astype(np.float32)
                    grads["W1"] = (xb.T @ dz1) + l2_reg * params["W1"]
                    grads["b1"] = np.sum(dz1, axis=0, keepdims=True)

                step += 1
                for k, g in grads.items():
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    m_hat = m[k] / (1.0 - beta1 ** step)
                    v_hat = v[k] / (1.0 - beta2 ** step)
                    params[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

            _, _, val_probs = forward_pass(Xva, params["W1"], params["b1"], params["W2"], params["b2"])
            val_loss = bce_loss(y_val, val_probs)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: val.copy() for k, val in params.items()}

            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                val_m = compute_iso_metrics(y_val, val_probs, 0.5)
                print(
                    f"  [{stage_name}] Epoch {epoch:03d}/{epochs:03d} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_m['Accuracy']*100:.1f}% | "
                    f"val_ACER={val_m['ACER']:.4f}"
                )

    print("\n--- Stage 1: Frozen Hidden Layer (Head Warm-up) ---")
    run_stage("Stage1", epochs_stage1, lr_stage1, freeze_hidden=True)

    print("\n--- Stage 2: Full Fine-Tuning (All Layers Unfrozen) ---")
    run_stage("Stage2", epochs_finetune, lr_finetune, freeze_hidden=False)

    # Calibrate threshold strictly on validation set (minimize ACER, tie-break on lower APCER)
    _, _, best_val_probs = forward_pass(
        Xva, best_weights["W1"], best_weights["b1"], best_weights["W2"], best_weights["b2"]
    )
    best_thr = 0.50
    best_key = (float("inf"), float("inf"))
    for thr in np.linspace(0.35, 0.58, 24):
        m_val = compute_iso_metrics(y_val, best_val_probs, float(thr))
        key = (m_val["ACER"], m_val["APCER"])
        if key < best_key:
            best_key = key
            best_thr = float(thr)

    return {
        "weights": best_weights,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "best_val_loss": round(best_val_loss, 4),
        "calibrated_threshold": round(best_thr, 4),
        "val_metrics": compute_iso_metrics(y_val, best_val_probs, best_thr),
    }


def main() -> None:
    backup_existing_model()
    model = PassiveFASModel()

    print("\n--- Extracting 36-D Features (External + Local Datasets) ---")
    X_ext_tr, y_ext_tr = load_features_from_split(model, EXTERNAL_DIR / "train", "external")
    X_ext_va, y_ext_va = load_features_from_split(model, EXTERNAL_DIR / "val", "external")
    X_ext_te, y_ext_te = load_features_from_split(model, EXTERNAL_DIR / "test", "external")

    X_loc_tr, y_loc_tr = load_features_from_split(model, LOCAL_DIR / "train", "local")
    X_loc_va, y_loc_va = load_features_from_split(model, LOCAL_DIR / "val", "local")
    X_loc_te, y_loc_te = load_features_from_split(model, LOCAL_DIR / "test", "local")

    # Combine train splits with 1:1 balanced local domain upweighting (prevents local spoof bias)
    train_X_parts = [X_ext_tr]
    train_y_parts = [y_ext_tr]
    if len(y_loc_tr) > 0:
        loc_live_mask = (y_loc_tr.reshape(-1) >= 0.5)
        loc_spoof_mask = ~loc_live_mask
        X_ll, y_ll = X_loc_tr[loc_live_mask], y_loc_tr[loc_live_mask]
        X_ls, y_ls = X_loc_tr[loc_spoof_mask], y_loc_tr[loc_spoof_mask]
        target_local_per_class = 250
        rng_bal = np.random.default_rng(SEED)
        if len(y_ll) > 0:
            idx_ll = rng_bal.choice(len(y_ll), size=target_local_per_class, replace=True)
            train_X_parts.append(X_ll[idx_ll])
            train_y_parts.append(y_ll[idx_ll])
        if len(y_ls) > 0:
            idx_ls = rng_bal.choice(len(y_ls), size=target_local_per_class, replace=True)
            train_X_parts.append(X_ls[idx_ls])
            train_y_parts.append(y_ls[idx_ls])

    X_train = np.vstack(train_X_parts)
    y_train = np.vstack(train_y_parts)

    X_val = np.vstack([X_ext_va, X_loc_va]) if len(y_loc_va) > 0 else X_ext_va
    y_val = np.vstack([y_ext_va, y_loc_va]) if len(y_loc_va) > 0 else y_ext_va

    result = train_two_stage_mlp(X_train, y_train, X_val, y_val)
    W = result["weights"]
    feat_mean = result["feat_mean"]
    feat_std = result["feat_std"]
    thr = result["calibrated_threshold"]

    # Evaluate on unseen test splits
    X_ext_te_n = (X_ext_te - feat_mean) / feat_std
    _, _, ext_te_probs = forward_pass(X_ext_te_n, W["W1"], W["b1"], W["W2"], W["b2"])
    ext_test_metrics = compute_iso_metrics(y_ext_te, ext_te_probs, thr)

    local_test_metrics = None
    if len(y_loc_te) > 0:
        X_loc_te_n = (X_loc_te - feat_mean) / feat_std
        _, _, loc_te_probs = forward_pass(X_loc_te_n, W["W1"], W["b1"], W["W2"], W["b2"])
        local_test_metrics = compute_iso_metrics(y_loc_te, loc_te_probs, thr)

    # Save weights in exact PassiveFASModel schema
    np.savez(
        WEIGHTS_PATH,
        W1=W["W1"].astype(np.float32),
        b1=W["b1"].astype(np.float32),
        W2=W["W2"].astype(np.float32),
        b2=W["b2"].astype(np.float32),
        feat_mean=feat_mean.astype(np.float32),
        feat_std=feat_std.astype(np.float32),
    )

    # Update passive_fas_config.json
    cfg = {}
    if CONFIG_PATH.exists():
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    cfg["dataset_version"] = "v2.0-Combined-External3600-Plus-Local"
    cfg["training_hyperparameters"] = {
        "batch_size": 32,
        "lr_stage1": 0.015,
        "lr_finetune": 0.005,
        "l2_reg": 1e-4,
        "local_train_upweight": LOCAL_TRAIN_UPWEIGHT,
    }
    cfg["input_dim"] = 36
    cfg["hidden_dim"] = 24
    cfg["liveness_threshold"] = thr
    cfg["saved_at"] = datetime.now(timezone.utc).isoformat()
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Save thesis evaluation report
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibrated_threshold": thr,
        "best_val_loss": result["best_val_loss"],
        "validation_metrics_iso_30107_3": result["val_metrics"],
        "external_unseen_test_iso_30107_3": ext_test_metrics,
        "local_unseen_test_iso_30107_3": local_test_metrics,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Drop-in reload smoke test
    reloaded = PassiveFASModel()
    reloaded.load_model()
    out = reloaded.forward(np.zeros((1, 36), dtype=np.float32))
    dummy_prob = float(np.asarray(out[-1] if isinstance(out, tuple) else out).reshape(-1)[0])
    assert 0.0 <= dummy_prob <= 1.0, "Reloaded model returned invalid probability!"

    print("\n=========================================================================")
    print(" COMBINED PASSIVE FAS RETRAINING COMPLETE (ISO/IEC 30107-3)")
    print("=========================================================================")
    print(f"Calibrated Threshold (val): {thr:.4f}")
    print(f"External Test (700 imgs)  : Acc={ext_test_metrics['Accuracy']*100:.2f}% | APCER={ext_test_metrics['APCER']:.4f} | BPCER={ext_test_metrics['BPCER']:.4f} | ACER={ext_test_metrics['ACER']:.4f}")
    if local_test_metrics:
        print(f"Local Test ({local_test_metrics['samples']} imgs)     : Acc={local_test_metrics['Accuracy']*100:.2f}% | APCER={local_test_metrics['APCER']:.4f} | BPCER={local_test_metrics['BPCER']:.4f} | ACER={local_test_metrics['ACER']:.4f}")
    print(f"[VERIFIED] Reloaded PassiveFASModel() smoke test PASSED (dummy_prob={dummy_prob:.4f})")
    print(f"[SAVED] Report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
