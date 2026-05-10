"""
model_b_train.py
================
Member 2 — Model B: Distractor & Hint Generator

Pipeline:
  Step 1  Candidate extraction  — frequency-based word selection from passage
  Step 2  Feature engineering   — OHE cosine similarity, char match, freq
  Step 3  Distractor Ranker     — Logistic Regression / Random Forest
  Step 4  Hint Scorer           — Logistic Regression on sentence features
  Step 5  Diversity penalty     — ensures 3 distractors are distinct
  Step 6  Save models           → models/model_b/traditional/

Usage:
    python src/model_b_train.py
"""

import os, re, string, logging, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp

from collections  import Counter
from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from sklearn.preprocessing  import normalize
from sklearn.metrics        import (precision_score, recall_score,
                                    f1_score, accuracy_score,
                                    confusion_matrix, ConfusionMatrixDisplay)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
MODEL_B  = os.path.join(ROOT, "models", "model_b", "traditional")
os.makedirs(MODEL_B, exist_ok=True)

_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))
STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","have","has","had",
    "do","does","did","will","would","could","should","may","might",
    "i","you","he","she","we","they","it","this","that","not","so","as",
    "if","then","its","all","just","also","up","out","about","into",
    "more","most","some","any","each","than","me","him","her","us","them",
}


# ════════════════════════════════════════════════════════════════════════════════
# TEXT UTILITIES
# ════════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    t = str(text).lower().translate(_PUNCT_TABLE)
    return " ".join(t.split())

def tokenise(text: str) -> list:
    return [w for w in clean_text(text).split()
            if len(w) > 1 and w not in STOPWORDS]

def sent_tokenise(text: str) -> list:
    """Minimal sentence splitter — no NLTK required."""
    text = str(text)
    # Split on ". ", "! ", "? " followed by capital or end-of-string
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [p.strip() for p in parts if len(p.strip()) > 15]


# ════════════════════════════════════════════════════════════════════════════════
# STEP 1 — CANDIDATE EXTRACTION
# ════════════════════════════════════════════════════════════════════════════════

def extract_candidates(article: str, correct_answer: str,
                       top_n: int = 20) -> list:
    """
    Return up to top_n candidate distractor phrases from the passage.
    Strategy: take the most frequent content words/bigrams in the article
    that are NOT in the correct answer.
    """
    answer_tokens = set(tokenise(correct_answer))
    art_tokens    = tokenise(article)

    # Unigrams
    uni_counts = Counter(art_tokens)
    # Bigrams
    bigram_counts = Counter(
        art_tokens[i] + " " + art_tokens[i+1]
        for i in range(len(art_tokens)-1)
    )

    candidates = []
    # Add frequent unigrams not in correct answer
    for word, cnt in uni_counts.most_common(top_n * 2):
        if word not in answer_tokens and len(word) > 2:
            candidates.append((word, cnt))
    # Add frequent bigrams
    for bg, cnt in bigram_counts.most_common(top_n):
        bg_toks = set(bg.split())
        if not bg_toks.intersection(answer_tokens):
            candidates.append((bg, cnt))

    # Sort by frequency, deduplicate, return phrases only
    seen = set()
    out  = []
    for phrase, _ in sorted(candidates, key=lambda x: -x[1]):
        if phrase not in seen:
            seen.add(phrase)
            out.append(phrase)
        if len(out) >= top_n:
            break
    return out


# ════════════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING FOR DISTRACTOR RANKING
# ════════════════════════════════════════════════════════════════════════════════

def ohe_vector(text: str, vocab: dict) -> np.ndarray:
    """Binary bag-of-words vector using the OHE vocabulary."""
    v = np.zeros(len(vocab), dtype=np.float32)
    for w in tokenise(text):
        if w in vocab:
            v[vocab[w]] = 1.0
    return v

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def char_overlap(a: str, b: str) -> float:
    """Character-level overlap ratio."""
    s1, s2 = set(a.lower()), set(b.lower())
    if not s2:
        return 0.0
    return len(s1 & s2) / len(s2)

def build_distractor_features(candidate: str, correct_answer: str,
                               article: str, question: str,
                               vocab: dict) -> np.ndarray:
    """
    8-feature vector per candidate:
      0  cosine(candidate, correct_answer)  — should be LOW for good distractor
      1  cosine(candidate, article)          — should be HIGH (plausible)
      2  cosine(candidate, question)         — should be MODERATE
      3  char_overlap(candidate, answer)     — should be LOW
      4  passage frequency (normalised)
      5  candidate length in words (norm)
      6  answer length in words (norm)
      7  1 - cosine(candidate, answer)       — explicit dissimilarity
    """
    v_cand = ohe_vector(candidate,      vocab)
    v_ans  = ohe_vector(correct_answer, vocab)
    v_art  = ohe_vector(article,        vocab)
    v_q    = ohe_vector(question,       vocab)

    # Passage frequency of candidate tokens
    art_tokens  = tokenise(article)
    cand_tokens = tokenise(candidate)
    freq = sum(art_tokens.count(t) for t in cand_tokens) / max(len(art_tokens), 1)

    cos_ca = cosine_sim(v_cand, v_ans)
    cos_cart = cosine_sim(v_cand, v_art)
    cos_cq  = cosine_sim(v_cand, v_q)

    return np.array([
        cos_ca,
        cos_cart,
        cos_cq,
        char_overlap(candidate, correct_answer),
        min(freq * 10, 1.0),
        min(len(cand_tokens) / 5.0, 1.0),
        min(len(tokenise(correct_answer)) / 5.0, 1.0),
        1.0 - cos_ca,
    ], dtype=np.float32)


# ════════════════════════════════════════════════════════════════════════════════
# STEP 3 — BUILD TRAINING DATA FOR DISTRACTOR RANKER
# ════════════════════════════════════════════════════════════════════════════════

def build_distractor_training_data(df: pd.DataFrame, vocab: dict,
                                   max_rows: int = 5000):
    """
    For each training example:
      - The three gold wrong options (A/B/C/D minus correct) are POSITIVE (label=1)
        i.e. they ARE good distractors
      - Random candidates extracted from passage are NEGATIVE (label=0)
    Returns X (n_samples, 8), y (n_samples,)
    """
    X_rows, y_rows = [], []
    answer_upper = df["answer"].str.strip().str.upper()
    OPTS = ["A","B","C","D"]

    for idx in range(min(max_rows, len(df))):
        row     = df.iloc[idx]
        article = str(row.get("article", ""))
        question= str(row.get("question",""))
        correct = row.get("answer","A").strip().upper()
        correct_text = str(row.get(correct, ""))

        if not article or not correct_text:
            continue

        # Positive: gold wrong options
        for opt in OPTS:
            if opt == correct:
                continue
            opt_text = str(row.get(opt, ""))
            if not opt_text.strip():
                continue
            feats = build_distractor_features(opt_text, correct_text,
                                               article, question, vocab)
            X_rows.append(feats)
            y_rows.append(1)   # good distractor

        # Negative: random frequent words that are bad distractors
        candidates = extract_candidates(article, correct_text, top_n=10)
        for cand in candidates[:4]:
            feats = build_distractor_features(cand, correct_text,
                                               article, question, vocab)
            X_rows.append(feats)
            y_rows.append(0)   # bad distractor

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.int32)
    log.info("  Distractor training data: X=%s  balance=%.3f", X.shape, y.mean())
    return X, y


# ════════════════════════════════════════════════════════════════════════════════
# STEP 4 — HINT SCORER TRAINING DATA
# ════════════════════════════════════════════════════════════════════════════════

def build_hint_training_data(df: pd.DataFrame, vocab: dict,
                              max_rows: int = 5000):
    """
    For each example, score each sentence in the article:
      Label 1  → sentence contains the correct answer text (gold hint)
      Label 0  → other sentences

    Features per sentence (6):
      0  cosine(sentence, question)
      1  cosine(sentence, correct_answer)
      2  keyword overlap (Jaccard)
      3  sentence position (0=first, 1=last)
      4  sentence length (normalised)
      5  cosine(sentence, question+answer combined)
    """
    X_rows, y_rows = [], []
    answer_upper = df["answer"].str.strip().str.upper()

    for idx in range(min(max_rows, len(df))):
        row     = df.iloc[idx]
        article = str(row.get("article",""))
        question= str(row.get("question",""))
        correct = row.get("answer","A").strip().upper()
        correct_text = str(row.get(correct,""))

        sents = sent_tokenise(article)
        if len(sents) < 2:
            continue

        ans_tokens = set(tokenise(correct_text))
        v_q   = ohe_vector(question, vocab)
        v_ans = ohe_vector(correct_text, vocab)
        v_comb= np.clip(v_q + v_ans, 0, 1)

        for i, sent in enumerate(sents):
            sent_tokens = set(tokenise(sent))
            v_s = ohe_vector(sent, vocab)

            union = sent_tokens | ans_tokens
            inter = sent_tokens & ans_tokens
            jaccard = len(inter)/len(union) if union else 0.0

            position = i / max(len(sents)-1, 1)
            length   = min(len(sent.split()) / 30.0, 1.0)

            feats = np.array([
                cosine_sim(v_s, v_q),
                cosine_sim(v_s, v_ans),
                jaccard,
                position,
                length,
                cosine_sim(v_s, v_comb),
            ], dtype=np.float32)

            # Label: 1 if sentence likely contains the answer
            label = 1 if (ans_tokens and
                          len(ans_tokens & sent_tokens) / max(len(ans_tokens),1) > 0.4) else 0
            X_rows.append(feats)
            y_rows.append(label)

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.int32)
    log.info("  Hint training data: X=%s  balance=%.3f", X.shape, y.mean())
    return X, y


# ════════════════════════════════════════════════════════════════════════════════
# DIVERSITY PENALTY
# ════════════════════════════════════════════════════════════════════════════════

def apply_diversity_penalty(candidates: list, scores: np.ndarray,
                             vocab: dict, penalty: float = 0.4) -> list:
    """
    Greedy diversity selection:
    Pick the top-scored candidate, then penalise remaining candidates
    that are too similar to already-selected ones.
    Returns list of (candidate, score) tuples.
    """
    if len(candidates) == 0:
        return []

    remaining   = list(zip(candidates, scores))
    selected    = []
    selected_v  = []

    while remaining and len(selected) < 3:
        # Pick highest scored
        remaining.sort(key=lambda x: -x[1])
        best_cand, best_score = remaining.pop(0)
        selected.append((best_cand, best_score))
        v_best = ohe_vector(best_cand, vocab)
        selected_v.append(v_best)

        # Penalise similar remaining candidates
        new_remaining = []
        for cand, score in remaining:
            v_c = ohe_vector(cand, vocab)
            max_sim = max(cosine_sim(v_c, v_sel) for v_sel in selected_v)
            penalised_score = score * (1 - penalty * max_sim)
            new_remaining.append((cand, penalised_score))
        remaining = new_remaining

    return selected


# ════════════════════════════════════════════════════════════════════════════════
# INFERENCE — GENERATE DISTRACTORS + HINTS FOR ONE EXAMPLE
# ════════════════════════════════════════════════════════════════════════════════

class ModelB:
    """
    Inference wrapper for Model B.
    distractor_model: LogisticRegression or RandomForest
    hint_model:       LogisticRegression
    vocab:            OHE vocabulary dict {word: index}
    """
    def __init__(self, distractor_model, hint_model, vocab):
        self.dist_model = distractor_model
        self.hint_model = hint_model
        self.vocab      = vocab

    def generate(self, article: str, question: str,
                 correct_answer: str, n_hints: int = 3):
        """
        Returns:
            distractors: list of 3 strings
            hints:       list of n_hints strings (most relevant first)
        """
        # ── Distractors ─────────────────────────────────────────────────────
        candidates = extract_candidates(article, correct_answer, top_n=30)
        if not candidates:
            distractors = ["[No distractor found]"] * 3
        else:
            feats = np.array([
                build_distractor_features(c, correct_answer, article, question, self.vocab)
                for c in candidates
            ], dtype=np.float32)
            # Score = P(good distractor)
            if hasattr(self.dist_model, "predict_proba"):
                scores = self.dist_model.predict_proba(feats)[:, 1]
            else:
                scores = self.dist_model.predict(feats).astype(float)

            diverse = apply_diversity_penalty(candidates, scores, self.vocab)
            distractors = [c for c, _ in diverse]
            # Pad if needed
            while len(distractors) < 3:
                distractors.append("[No distractor]")

        # ── Hints ────────────────────────────────────────────────────────────
        sents = sent_tokenise(article)
        if not sents:
            hints = [article[:150]]
        else:
            hint_feats = []
            for sent in sents:
                v_s   = ohe_vector(sent, self.vocab)
                v_q   = ohe_vector(question, self.vocab)
                v_ans = ohe_vector(correct_answer, self.vocab)
                v_comb= np.clip(v_q + v_ans, 0, 1)
                ans_tok  = set(tokenise(correct_answer))
                sent_tok = set(tokenise(sent))
                union    = sent_tok | ans_tok
                inter    = sent_tok & ans_tok
                jaccard  = len(inter)/len(union) if union else 0.0
                hint_feats.append(np.array([
                    cosine_sim(v_s, v_q),
                    cosine_sim(v_s, v_ans),
                    jaccard,
                    sents.index(sent)/max(len(sents)-1,1),
                    min(len(sent.split())/30.0, 1.0),
                    cosine_sim(v_s, v_comb),
                ], dtype=np.float32))

            hint_feats = np.array(hint_feats)
            try:
                if hasattr(self.hint_model, "predict_proba"):
                    hint_scores = self.hint_model.predict_proba(hint_feats)[:, 1]
                else:
                    hint_scores = self.hint_model.predict(hint_feats).astype(float)
            except Exception:
                # Hint model not fitted; fallback to sentence position
                hint_scores = np.arange(len(sents))[::-1] / max(len(sents), 1)

            # Sort sentences by relevance score descending
            ranked = sorted(zip(sents, hint_scores), key=lambda x: -x[1])
            hints  = [s for s, _ in ranked[:n_hints]]

        return distractors, hints


# ════════════════════════════════════════════════════════════════════════════════
# EVALUATION FOR MODEL B
# ════════════════════════════════════════════════════════════════════════════════

def evaluate_distractor_ranker(name, model, X, y, out_dir, split="val"):
    preds = model.predict(X)
    acc   = accuracy_score(y, preds)
    prec  = precision_score(y, preds, zero_division=0)
    rec   = recall_score(y, preds, zero_division=0)
    f1    = f1_score(y, preds, zero_division=0)
    log.info("  [%s | %s]  Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f",
             name, split.upper(), acc, prec, rec, f1)

    # Confusion matrix
    cm   = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(cm, display_labels=["Bad Dist.","Good Dist."]).plot(
        ax=ax, colorbar=False, cmap="Greens")
    ax.set_title(f"Distractor Ranker CM — {name} ({split})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"dist_cm_{name.replace(' ','_').lower()}_{split}.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)

    return dict(Model=name, Split=split,
                Accuracy=round(acc,4), Precision=round(prec,4),
                Recall=round(rec,4), F1=round(f1,4))


def evaluate_hint_scorer(name, model, X, y, out_dir, split="val"):
    preds = model.predict(X)
    acc   = accuracy_score(y, preds)
    prec  = precision_score(y, preds, zero_division=0)
    rec   = recall_score(y, preds, zero_division=0)
    f1    = f1_score(y, preds, zero_division=0)
    log.info("  [Hint %s | %s]  Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f",
             name, split.upper(), acc, prec, rec, f1)
    return dict(Model=f"Hint-{name}", Split=split,
                Accuracy=round(acc,4), Precision=round(prec,4),
                Recall=round(rec,4), F1=round(f1,4))


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def run_model_b(proc_dir=PROC_DIR, out_dir=MODEL_B, max_train=5000, max_val=1000):
    os.makedirs(out_dir, exist_ok=True)

    # ── Load vocabulary from OHE vectorizer ──────────────────────────────────
    ohe_path = os.path.join(proc_dir, "ohe_vectorizer.pkl")
    if not os.path.exists(ohe_path):
        log.error("OHE vectorizer not found: %s", ohe_path)
        log.error("Run src/preprocessing.py first.")
        return

    from sklearn.feature_extraction.text import CountVectorizer
    ohe_vec = joblib.load(ohe_path)
    if hasattr(ohe_vec, '_vec'):
        vocab = ohe_vec._vec.vocabulary_
    elif hasattr(ohe_vec, 'vocabulary_'):
        vocab = ohe_vec.vocabulary_
    else:
        vocab = ohe_vec.vocabulary_
    log.info("Loaded vocabulary: %d words", len(vocab))

    # ── Load clean DataFrames ─────────────────────────────────────────────────
    train_df = pd.read_csv(os.path.join(proc_dir, "train_clean.csv"))
    val_df   = pd.read_csv(os.path.join(proc_dir, "val_clean.csv"))
    log.info("Train rows=%d  Val rows=%d", len(train_df), len(val_df))

    # ── Build training data ───────────────────────────────────────────────────
    log.info("[1/4] Building distractor training data (%d rows) ...", max_train)
    X_dist_train, y_dist_train = build_distractor_training_data(
        train_df, vocab, max_rows=max_train)
    X_dist_val, y_dist_val = build_distractor_training_data(
        val_df, vocab, max_rows=max_val)

    log.info("[2/4] Building hint training data (%d rows) ...", max_train)
    X_hint_train, y_hint_train = build_hint_training_data(
        train_df, vocab, max_rows=max_train)
    X_hint_val, y_hint_val = build_hint_training_data(
        val_df, vocab, max_rows=max_val)

    # ── Train distractor models ───────────────────────────────────────────────
    log.info("[3/4] Training distractor rankers ...")

    lr_dist = LogisticRegression(C=1.0, max_iter=300,
                                  class_weight="balanced", random_state=42)
    lr_dist.fit(X_dist_train, y_dist_train)
    log.info("  LR Distractor trained.")

    rf_dist = RandomForestClassifier(n_estimators=100, max_depth=8,
                                      class_weight="balanced", random_state=42,
                                      n_jobs=-1)
    rf_dist.fit(X_dist_train, y_dist_train)
    log.info("  RF Distractor trained.")

    # ── Train hint scorer ─────────────────────────────────────────────────────
    log.info("[4/4] Training hint scorer ...")
    lr_hint = LogisticRegression(C=1.0, max_iter=300,
                                  class_weight="balanced", random_state=42)
    
    if len(X_hint_train) > 0:
        lr_hint.fit(X_hint_train, y_hint_train)
        log.info("  LR Hint Scorer trained.")
    else:
        log.warning("  No hint training data available; skipping hint scorer training.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = []
    log.info("\n--- Distractor Ranker Evaluation ---")
    results.append(evaluate_distractor_ranker(
        "LR-Distractor", lr_dist, X_dist_val, y_dist_val, out_dir, "val"))
    results.append(evaluate_distractor_ranker(
        "RF-Distractor", rf_dist, X_dist_val, y_dist_val, out_dir, "val"))

    log.info("\n--- Hint Scorer Evaluation ---")
    if len(X_hint_val) > 0:
        results.append(evaluate_hint_scorer(
            "LR-Hint", lr_hint, X_hint_val, y_hint_val, out_dir, "val"))
    else:
        log.warning("No hint validation data available; skipping hint scorer evaluation.")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    _plot_model_b_results(results, out_dir)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(out_dir, "model_b_results.csv"), index=False)
    log.info("Results saved → %s", os.path.join(out_dir, "model_b_results.csv"))
    print("\n" + df_res.to_string(index=False))

    # ── Save models ───────────────────────────────────────────────────────────
    best_dist = lr_dist   # swap to rf_dist if RF wins on val
    joblib.dump(lr_dist,   os.path.join(out_dir, "lr_distractor.pkl"))
    joblib.dump(rf_dist,   os.path.join(out_dir, "rf_distractor.pkl"))
    joblib.dump(lr_hint,   os.path.join(out_dir, "lr_hint.pkl"))
    model_b = ModelB(best_dist, lr_hint, vocab)
    joblib.dump(model_b,   os.path.join(out_dir, "model_b.pkl"))
    log.info("Model B saved → %s", out_dir)

    # ── Quick smoke test ──────────────────────────────────────────────────────
    log.info("\n--- Smoke Test ---")
    sample = train_df.iloc[0]
    correct_opt  = sample["answer"].strip().upper()
    correct_text = str(sample.get(correct_opt, ""))
    distractors, hints = model_b.generate(
        str(sample["article"]), str(sample["question"]), correct_text)
    log.info("  Article   : %s ...", str(sample["article"])[:80])
    log.info("  Question  : %s", str(sample["question"])[:80])
    log.info("  Correct   : %s", correct_text[:60])
    log.info("  Distractors:")
    for i, d in enumerate(distractors, 1):
        log.info("    D%d: %s", i, d)
    log.info("  Hints:")
    for i, h in enumerate(hints, 1):
        log.info("    H%d: %s ...", i, h[:100])

    return model_b, df_res


def _plot_model_b_results(results, out_dir):
    df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(9, 5))
    x      = np.arange(len(df))
    width  = 0.2
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    colors  = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + i*width, df[m], width, label=m, color=c,
               alpha=0.85, edgecolor="white")
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Model B — Distractor & Hint Performance (Validation Set)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_b_comparison.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Model B chart saved.")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_model_b()
