"""
model_a_ensemble.py
===================
Member 2 — Model A Ensemble

Takes the three trained Model A classifiers from Member 1:
  - logistic_regression.pkl   (binary: option correct/wrong, 5006 OHE features)
  - svm_linear.pkl            (binary: LinearSVC, 5006 OHE features)
  - naive_bayes_qtype.pkl     (question-type classifier, 5000 OHE features)

Builds two ensemble strategies on top:
  1. Soft-vote ensemble  (LR + SVM probability average)
  2. Stacking meta-classifier  (LR + SVM base → Logistic Regression meta)

Usage:
    python src/model_a_ensemble.py
"""

import os, logging, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.linear_model    import LogisticRegression
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.metrics         import (accuracy_score, f1_score,
                                     precision_score, recall_score,
                                     confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_predict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(ROOT, "data", "processed")
MODEL_A   = os.path.join(ROOT, "models", "model_a", "traditional")
MODEL_OUT = os.path.join(ROOT, "models", "model_a", "traditional")

# ── Load base models ──────────────────────────────────────────────────────────

def load_base_models():
    log.info("Loading base models from Member 1 ...")
    lr  = joblib.load(os.path.join(MODEL_A, "logistic_regression.pkl"))
    svm = joblib.load(os.path.join(MODEL_A, "svm_linear.pkl"))
    nb  = joblib.load(os.path.join(MODEL_A, "naive_bayes_qtype.pkl"))
    log.info("  LR  classes=%s  features=%d", lr.classes_, lr.n_features_in_)
    log.info("  SVM classes=%s  features=%d", svm.classes_, svm.n_features_in_)
    log.info("  NB  classes=%s  features=%d", nb.classes_, nb.n_features_in_)
    return lr, svm, nb


# ── Load processed data ───────────────────────────────────────────────────────

def load_data():
    log.info("Loading processed features from data/processed/ ...")
    X_train = sp.load_npz(os.path.join(PROC_DIR, "X_train_ohe.npz"))
    X_val   = sp.load_npz(os.path.join(PROC_DIR, "X_val_ohe.npz"))
    X_test  = sp.load_npz(os.path.join(PROC_DIR, "X_test_ohe.npz"))
    y_train = np.load(os.path.join(PROC_DIR, "y_train_ver.npy"))
    y_val   = np.load(os.path.join(PROC_DIR, "y_val_ver.npy"))
    y_test  = np.load(os.path.join(PROC_DIR, "y_test_ver.npy"))
    log.info("  X_train=%s  y_train balance=%.3f", X_train.shape, y_train.mean())
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Calibrate SVM (LinearSVC has no predict_proba) ───────────────────────────

def calibrate_svm(svm, X_train, y_train):
    log.info("Calibrating SVM with Platt scaling (CalibratedClassifierCV) ...")
    cal_svm = CalibratedClassifierCV(svm, cv=3, method="sigmoid")
    cal_svm.fit(X_train, y_train)
    log.info("  SVM calibration done.")
    return cal_svm


# ══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE 1 — Soft-Vote (LR + calibrated SVM)
# ══════════════════════════════════════════════════════════════════════════════

class SoftVoteEnsemble:
    """
    Averages class-probability vectors from LR and calibrated SVM.
    Weights can be tuned; default is equal weighting.
    """
    def __init__(self, lr, cal_svm, weights=(0.5, 0.5)):
        self.lr      = lr
        self.cal_svm = cal_svm
        self.weights = weights

    def predict_proba(self, X):
        w1, w2 = self.weights
        p_lr  = self.lr.predict_proba(X)
        p_svm = self.cal_svm.predict_proba(X)
        return w1 * p_lr + w2 * p_svm

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


# ══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE 2 — Stacking (LR + SVM → meta LR)
# ══════════════════════════════════════════════════════════════════════════════

class StackingEnsemble:
    """
    Trains a Logistic Regression meta-classifier on the probability
    outputs of the base models.
    """
    def __init__(self, lr, cal_svm):
        self.lr      = lr
        self.cal_svm = cal_svm
        self.meta    = LogisticRegression(C=1.0, max_iter=500,
                                          random_state=42, solver="lbfgs")

    def _make_meta_features(self, X):
        p_lr  = self.lr.predict_proba(X)        # (n, 2)
        p_svm = self.cal_svm.predict_proba(X)   # (n, 2)
        return np.hstack([p_lr, p_svm])          # (n, 4)

    def fit(self, X_train, y_train):
        log.info("  Building meta-features for stacking (train) ...")
        Z = self._make_meta_features(X_train)
        log.info("  Meta-feature matrix shape: %s", Z.shape)
        self.meta.fit(Z, y_train)
        log.info("  Meta-classifier trained.")
        return self

    def predict_proba(self, X):
        return self.meta.predict_proba(self._make_meta_features(X))

    def predict(self, X):
        return self.meta.predict(self._make_meta_features(X))

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


# ── Evaluation helper ─────────────────────────────────────────────────────────

def evaluate(name, model, X, y, split="val"):
    preds = model.predict(X)
    acc   = accuracy_score(y, preds)
    f1    = f1_score(y, preds, average="macro")
    prec  = precision_score(y, preds, average="macro", zero_division=0)
    rec   = recall_score(y, preds, average="macro", zero_division=0)
    em    = acc   # for binary verification, Exact Match == Accuracy
    log.info("  [%s | %s]  Acc=%.4f  MacroF1=%.4f  Prec=%.4f  Rec=%.4f",
             name, split.upper(), acc, f1, prec, rec)
    return dict(Model=name, Split=split,
                Accuracy=round(acc,4), MacroF1=round(f1,4),
                ExactMatch=round(em,4), Precision=round(prec,4),
                Recall=round(rec,4))


def plot_confusion(name, model, X, y, out_dir, split="val"):
    preds = model.predict(X)
    cm    = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(5,4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Wrong","Correct"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {name} ({split})")
    fig.tight_layout()
    path = os.path.join(out_dir, f"cm_{name.replace(' ','_').lower()}_{split}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("  Confusion matrix saved: %s", path)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ensemble(proc_dir=PROC_DIR, out_dir=MODEL_OUT):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load everything
    lr, svm_raw, nb = load_base_models()

    # Check if processed data exists
    if not os.path.exists(os.path.join(proc_dir, "X_train_ohe.npz")):
        log.warning("Processed data not found at %s", proc_dir)
        log.warning("Run src/preprocessing.py first to generate feature matrices.")
        log.warning("Saving ensemble wrappers only (no evaluation).")
        _save_ensemble_stubs(lr, svm_raw, out_dir)
        return

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    # 2. Calibrate SVM
    cal_svm = calibrate_svm(svm_raw, X_train, y_train)

    # 3. Build ensembles
    log.info("Building Soft-Vote Ensemble ...")
    soft = SoftVoteEnsemble(lr, cal_svm)   # no extra training needed

    log.info("Building Stacking Ensemble ...")
    stack = StackingEnsemble(lr, cal_svm)
    stack.fit(X_train, y_train)

    # 4. Individual baselines for comparison
    results = []

    log.info("\n--- Individual Model Performance (val) ---")
    lr_preds = lr.predict(X_val)
    results.append(dict(
        Model="LR (Member 1)", Split="val",
        Accuracy=round(accuracy_score(y_val, lr_preds),4),
        MacroF1=round(f1_score(y_val, lr_preds, average="macro"),4),
        ExactMatch=round(accuracy_score(y_val, lr_preds),4),
        Precision=round(precision_score(y_val, lr_preds, average="macro", zero_division=0),4),
        Recall=round(recall_score(y_val, lr_preds, average="macro", zero_division=0),4),
    ))
    log.info("  LR Acc=%.4f", results[-1]["Accuracy"])

    log.info("\n--- Ensemble Performance (val) ---")
    results.append(evaluate("Soft-Vote Ensemble", soft,  X_val, y_val, "val"))
    results.append(evaluate("Stacking Ensemble",  stack, X_val, y_val, "val"))

    log.info("\n--- Ensemble Performance (test) ---")
    results.append(evaluate("Soft-Vote Ensemble", soft,  X_test, y_test, "test"))
    results.append(evaluate("Stacking Ensemble",  stack, X_test, y_test, "test"))

    # 5. Confusion matrices
    plot_confusion("Soft-Vote", soft,  X_val, y_val, out_dir, "val")
    plot_confusion("Stacking",  stack, X_val, y_val, out_dir, "val")
    plot_confusion("Soft-Vote", soft,  X_test, y_test, out_dir, "test")
    plot_confusion("Stacking",  stack, X_test, y_test, out_dir, "test")

    # 6. Comparison bar chart
    _plot_comparison(results, out_dir)

    # 7. Save results CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "ensemble_results.csv")
    df.to_csv(csv_path, index=False)
    log.info("Results saved → %s", csv_path)
    print("\n" + df.to_string(index=False))

    # 8. Save models
    joblib.dump(cal_svm, os.path.join(out_dir, "svm_calibrated.pkl"))
    joblib.dump(soft,    os.path.join(out_dir, "soft_vote_ensemble.pkl"))
    joblib.dump(stack,   os.path.join(out_dir, "stacking_ensemble.pkl"))
    log.info("Ensemble models saved.")

    return soft, stack, df


def _save_ensemble_stubs(lr, svm_raw, out_dir):
    """Save calibration wrapper without data — inference-only mode."""
    cal_svm = CalibratedClassifierCV(svm_raw, cv=3, method="sigmoid")
    soft    = SoftVoteEnsemble(lr, svm_raw)   # uncalibrated — for stub only
    stack   = StackingEnsemble(lr, svm_raw)
    joblib.dump(soft,  os.path.join(out_dir, "soft_vote_ensemble.pkl"))
    joblib.dump(stack, os.path.join(out_dir, "stacking_ensemble.pkl"))
    log.info("Ensemble stubs saved (no calibration / no evaluation).")


def _plot_comparison(results, out_dir):
    df = pd.DataFrame(results)
    val_df = df[df.Split == "val"].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    x      = np.arange(len(val_df))
    width  = 0.22
    metrics = ["Accuracy", "MacroF1", "Precision", "Recall"]
    colors  = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i*width, val_df[metric], width, label=metric,
               color=color, alpha=0.85, edgecolor="white")
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(val_df["Model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Model A — Ensemble Comparison (Validation Set)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9)
    ax.axhline(0.25, color="gray", linestyle="--", linewidth=0.8,
               alpha=0.5, label="Random baseline")
    fig.tight_layout()
    path = os.path.join(out_dir, "ensemble_comparison.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Comparison chart saved: %s", path)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_ensemble()
