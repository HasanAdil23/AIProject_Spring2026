"""
preprocessing.py
================
RACE Dataset Preprocessing Pipeline

Instructor requirement:
  Download ONE file from Kaggle (train.csv) and split 80 / 10 / 10.

Usage:
    python src/preprocessing.py
"""

import os, re, string, logging, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import LabelEncoder, normalize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

RAW_DIR  = os.path.join("data", "raw")
PROC_DIR = os.path.join("data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

OPTION_LABELS = ["A", "B", "C", "D"]

ENGLISH_STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","must","am","its","it","this","that","these","those",
    "i","you","he","she","we","they","me","him","her","us","them","my","your",
    "his","our","their","what","which","who","whom","when","where","why","how",
    "all","any","each","few","more","most","other","some","such","no","not",
    "only","same","so","than","too","very","just","as","if","then","because",
    "up","out","about","into","through","during","before","after","above",
    "below","between","own","again","further","once","there","here","both","also",
}


# ════════════════════════════════════════════════════════════════════════════════
# 1. LOAD + SPLIT
# ════════════════════════════════════════════════════════════════════════════════

def load_and_split(raw_dir=RAW_DIR, filename="train.csv",
                   train_ratio=0.80, val_ratio=0.10, test_ratio=0.10,
                   random_state=42):
    csv_path = os.path.join(raw_dir, filename)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"\n[ERROR] {csv_path} not found.\n"
            "Download train.csv from Kaggle and place it in data/raw/")

    log.info("Loading %s ...", csv_path)
    df = pd.read_csv(csv_path)
    log.info("Full dataset shape: %s", df.shape)
    _validate_schema(df, filename)

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df, test_size=temp_ratio,
        stratify=df["answer"].str.strip().str.upper(),
        random_state=random_state)
    val_df, test_df = train_test_split(
        temp_df, test_size=test_ratio / temp_ratio,
        stratify=temp_df["answer"].str.strip().str.upper(),
        random_state=random_state)

    for d in [train_df, val_df, test_df]:
        d.reset_index(drop=True, inplace=True)

    total = len(df)
    log.info("Split -> Train:%d (%.0f%%)  Val:%d (%.0f%%)  Test:%d (%.0f%%)",
             len(train_df), 100*len(train_df)/total,
             len(val_df),   100*len(val_df)/total,
             len(test_df),  100*len(test_df)/total)

    for name, sdf in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        dist = sdf["answer"].str.upper().value_counts(normalize=True).sort_index()
        log.info("  %s balance: %s", name,
                 {k: f"{v*100:.1f}%" for k, v in dist.items()})

    train_df.to_csv(os.path.join(raw_dir, "train_split.csv"), index=False)
    val_df  .to_csv(os.path.join(raw_dir, "val_split.csv"),   index=False)
    test_df .to_csv(os.path.join(raw_dir, "test_split.csv"),  index=False)
    return train_df, val_df, test_df


def _validate_schema(df, name):
    required = {"article", "question", "A", "B", "C", "D", "answer"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"'{name}' missing columns: {missing}")
    before = len(df)
    df.dropna(subset=["article", "question", "answer"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    if len(df) < before:
        log.warning("Dropped %d null rows.", before - len(df))


# ════════════════════════════════════════════════════════════════════════════════
# 2. TEXT CLEANING  (vectorized)
# ════════════════════════════════════════════════════════════════════════════════

_PUNCT_TABLE = str.maketrans(string.punctuation, " "*len(string.punctuation))

def _clean_series(s):
    return (s.fillna("").str.lower()
             .str.translate(_PUNCT_TABLE)
             .str.split().str.join(" "))

def clean_df(df):
    df = df.copy()
    for col in ["article", "question", "A", "B", "C", "D"]:
        df[f"{col}_raw"] = df[col]
        df[col] = _clean_series(df[col])
    log.info("  Text cleaning done (%d rows).", len(df))
    return df


# ════════════════════════════════════════════════════════════════════════════════
# 3. VERIFICATION ROW EXPANSION  (vectorized)
# ════════════════════════════════════════════════════════════════════════════════

def build_verification_rows(df):
    """Expand each row into 4 rows (one per option). Uses pd.concat — fast."""
    answer_upper = df["answer"].str.strip().str.upper()
    frames = []
    for opt in OPTION_LABELS:
        frame = pd.DataFrame({
            "id"          : df.get("id", pd.Series(range(len(df)))).values,
            "article"     : df["article"].values,
            "question"    : df["question"].values,
            "option_text" : df[opt].fillna("").values,
            "option_label": opt,
            "label"       : (answer_upper == opt).astype(int).values,
        })
        frame["combined_text"] = (frame["article"] + " " +
                                  frame["article"] + " " +
                                  frame["question"] + " " +
                                  frame["option_text"])
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    log.info("  Verification rows: %d  (label balance=%.3f)",
             len(out), out["label"].mean())
    return out


# ════════════════════════════════════════════════════════════════════════════════
# 4a. ONE-HOT ENCODING
# ════════════════════════════════════════════════════════════════════════════════

class OneHotTextEncoder:
    def __init__(self, max_features=5_000, min_df=2):
        self._vec = CountVectorizer(
            max_features=max_features, min_df=min_df,
            stop_words="english", binary=True,
            ngram_range=(1,1), token_pattern=r"(?u)\b[a-z]{2,}\b")

    def fit_transform(self, texts):
        X = self._vec.fit_transform(texts)
        log.info("  OHE fit_transform shape=%s vocab=%d",
                 X.shape, len(self._vec.vocabulary_))
        return X

    def transform(self, texts):
        return self._vec.transform(texts)

    def get_feature_names(self):
        return self._vec.get_feature_names_out()

    @property
    def vocabulary_(self):
        return self._vec.vocabulary_

    def save(self, path):
        joblib.dump(self._vec, path)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        obj._vec = joblib.load(path)
        return obj


# ════════════════════════════════════════════════════════════════════════════════
# 4b. TF-IDF  (optional)
# ════════════════════════════════════════════════════════════════════════════════

class TFIDFEncoder:
    def __init__(self, max_features=10_000, sublinear_tf=True,
                 ngram_range=(1,2), min_df=2, max_df=0.95):
        self._vec = TfidfVectorizer(
            max_features=max_features, stop_words="english",
            sublinear_tf=sublinear_tf, ngram_range=ngram_range,
            min_df=min_df, max_df=max_df, norm="l2",
            token_pattern=r"(?u)\b[a-z]{2,}\b")

    def fit_transform(self, texts):
        X = self._vec.fit_transform(texts)
        log.info("  TF-IDF fit_transform shape=%s vocab=%d",
                 X.shape, len(self._vec.vocabulary_))
        return X

    def transform(self, texts):
        return self._vec.transform(texts)

    def get_feature_names(self):
        return self._vec.get_feature_names_out()

    def save(self, path):
        joblib.dump(self._vec, path)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        obj._vec = joblib.load(path)
        return obj


# ════════════════════════════════════════════════════════════════════════════════
# 5. LEXICAL FEATURES  — 100% sparse matrix arithmetic, zero Python loops
# ════════════════════════════════════════════════════════════════════════════════

def _batched_diag_cosine(A, B, batch_size=2000):
    """
    Cosine similarity between matching rows of A and B, computed in batches.
    Never builds an N x N matrix — safe for 281k rows.
    """
    A_norm = normalize(A, norm="l2")
    B_norm = normalize(B, norm="l2")
    n      = A.shape[0]
    result = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end  = min(start + batch_size, n)
        dot  = A_norm[start:end].multiply(B_norm[start:end]).sum(axis=1)
        result[start:end] = np.asarray(dot).ravel()
    return result


def compute_lexical_features(df, ohe_enc, batch_size=2000):
    """
    6 features per verification row — all computed using sparse matrix math.
    No Python loops anywhere in this function.

    Index  Feature
    ─────  ──────────────────────────────────────────────────────────
    0      cosine(article,  option)   batched, RAM-safe
    1      cosine(question, option)   batched, RAM-safe
    2      Jaccard(question, option)  via sparse elementwise multiply
    3      Normalised option length   (word count / 20, capped 1.0)
    4      Article coverage of option (shared words / option words)
    5      Normalised question length (word count / 20, capped 1.0)
    """
    log.info("  Vectorizing articles / questions / options ...")
    art_vecs = ohe_enc.transform(df["article"]    .tolist())
    q_vecs   = ohe_enc.transform(df["question"]   .tolist())
    opt_vecs = ohe_enc.transform(df["option_text"].tolist())

    # ── f0, f1: batched diagonal cosine ──────────────────────────────────────
    log.info("  Batched cosine similarities (batch=%d) ...", batch_size)
    f0 = _batched_diag_cosine(art_vecs, opt_vecs, batch_size)
    f1 = _batched_diag_cosine(q_vecs,  opt_vecs, batch_size)

    # ── f2: Jaccard(question, option) via sparse matrix ops ──────────────────
    # OHE is binary, so:
    #   A .multiply(B)  = elementwise AND  → intersection
    #   |A| + |B| - intersection = union
    log.info("  Sparse matrix token overlap features ...")

    q_counts   = np.asarray(q_vecs  .sum(axis=1)).ravel()  # words per question
    opt_counts = np.asarray(opt_vecs.sum(axis=1)).ravel()  # words per option
    art_counts = np.asarray(art_vecs.sum(axis=1)).ravel()  # words per article

    inter_qopt = np.asarray(
        q_vecs.multiply(opt_vecs).sum(axis=1)).ravel()     # |q ∩ opt|
    union_qopt = q_counts + opt_counts - inter_qopt        # |q ∪ opt|

    f2 = np.where(union_qopt > 0,
                  inter_qopt / union_qopt, 0.0).astype(np.float32)  # Jaccard

    # ── f3: normalised option length ──────────────────────────────────────────
    f3 = np.clip(opt_counts / 20.0, 0.0, 1.0).astype(np.float32)

    # ── f4: fraction of option tokens present in article ─────────────────────
    inter_opt_art = np.asarray(
        opt_vecs.multiply(art_vecs).sum(axis=1)).ravel()   # |opt ∩ art|
    f4 = np.where(opt_counts > 0,
                  inter_opt_art / opt_counts, 0.0).astype(np.float32)

    # ── f5: normalised question length ────────────────────────────────────────
    f5 = np.clip(q_counts / 20.0, 0.0, 1.0).astype(np.float32)

    features = np.column_stack([f0, f1, f2, f3, f4, f5])
    log.info("  Lexical features done  shape=%s", features.shape)
    return features


# ════════════════════════════════════════════════════════════════════════════════
# 6. LABEL ENCODING
# ════════════════════════════════════════════════════════════════════════════════

def encode_labels(df):
    le = LabelEncoder()
    y  = le.fit_transform(df["answer"].str.strip().str.upper())
    log.info("  Labels: %s  dist=%s",
             le.classes_.tolist(), dict(zip(le.classes_, np.bincount(y))))
    return y, le

def _apply_le(df, le):
    return le.transform(df["answer"].str.strip().str.upper())


# ════════════════════════════════════════════════════════════════════════════════
# 7. MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════════

def run_preprocessing_pipeline(
    raw_dir="data/raw", proc_dir="data/processed",
    source_filename="train.csv",
    train_ratio=0.80, val_ratio=0.10, test_ratio=0.10,
    random_state=42,
    ohe_max_features=5_000,
    tfidf_max_features=10_000,
    build_tfidf=True,
    lex_batch_size=2_000,
):
    os.makedirs(proc_dir, exist_ok=True)
    log.info("="*60)
    log.info("RACE Preprocessing Pipeline  START")
    log.info("Source : %s/%s", raw_dir, source_filename)
    log.info("Split  : %.0f / %.0f / %.0f",
             train_ratio*100, val_ratio*100, test_ratio*100)
    log.info("="*60)

    # 1. Load + split
    train_df, val_df, test_df = load_and_split(
        raw_dir, source_filename,
        train_ratio, val_ratio, test_ratio, random_state)

    # 2. Clean
    log.info("[2/7] Cleaning text ...")
    train_df = clean_df(train_df)
    val_df   = clean_df(val_df)
    test_df  = clean_df(test_df)
    for name, df in [("train",train_df),("val",val_df),("test",test_df)]:
        df.to_csv(os.path.join(proc_dir, f"{name}_clean.csv"), index=False)
    log.info("      Cleaned CSVs saved.")

    # 3. Verification rows
    log.info("[3/7] Building verification rows ...")
    vr_train = build_verification_rows(train_df)
    vr_val   = build_verification_rows(val_df)
    vr_test  = build_verification_rows(test_df)
    for name, df in [("train",vr_train),("val",vr_val),("test",vr_test)]:
        df.to_csv(os.path.join(proc_dir, f"vr_{name}.csv"), index=False)
    log.info("      Verification CSVs saved.")

    # 4. OHE
    log.info("[4/7] One-Hot Encoding ...")
    ohe_enc     = OneHotTextEncoder(max_features=ohe_max_features)
    log.info("      Fitting on train ...")
    X_train_ohe = ohe_enc.fit_transform(vr_train["combined_text"].tolist())
    log.info("      Transforming val ...")
    X_val_ohe   = ohe_enc.transform(vr_val  ["combined_text"].tolist())
    log.info("      Transforming test ...")
    X_test_ohe  = ohe_enc.transform(vr_test ["combined_text"].tolist())
    sp.save_npz(os.path.join(proc_dir,"X_train_ohe.npz"), X_train_ohe)
    sp.save_npz(os.path.join(proc_dir,"X_val_ohe.npz"),   X_val_ohe)
    sp.save_npz(os.path.join(proc_dir,"X_test_ohe.npz"),  X_test_ohe)
    ohe_enc.save(os.path.join(proc_dir,"ohe_vectorizer.pkl"))
    log.info("      OHE matrices saved.")

    # 5. Lexical features
    log.info("[5/7] Lexical features ...")
    log.info("      Train (%d rows) ...", len(vr_train))
    lex_train = compute_lexical_features(vr_train, ohe_enc, lex_batch_size)
    log.info("      Val (%d rows) ...", len(vr_val))
    lex_val   = compute_lexical_features(vr_val,   ohe_enc, lex_batch_size)
    log.info("      Test (%d rows) ...", len(vr_test))
    lex_test  = compute_lexical_features(vr_test,  ohe_enc, lex_batch_size)
    np.save(os.path.join(proc_dir,"lex_train.npy"), lex_train)
    np.save(os.path.join(proc_dir,"lex_val.npy"),   lex_val)
    np.save(os.path.join(proc_dir,"lex_test.npy"),  lex_test)
    log.info("      Lexical features saved.")

    # 6. TF-IDF (optional)
    if build_tfidf:
        log.info("[6/7] TF-IDF (optional) ...")
        tfidf_enc     = TFIDFEncoder(max_features=tfidf_max_features)
        log.info("      Fitting on train ...")
        X_train_tfidf = tfidf_enc.fit_transform(vr_train["combined_text"].tolist())
        log.info("      Transforming val ...")
        X_val_tfidf   = tfidf_enc.transform(vr_val  ["combined_text"].tolist())
        log.info("      Transforming test ...")
        X_test_tfidf  = tfidf_enc.transform(vr_test ["combined_text"].tolist())
        sp.save_npz(os.path.join(proc_dir,"X_train_tfidf.npz"), X_train_tfidf)
        sp.save_npz(os.path.join(proc_dir,"X_val_tfidf.npz"),   X_val_tfidf)
        sp.save_npz(os.path.join(proc_dir,"X_test_tfidf.npz"),  X_test_tfidf)
        tfidf_enc.save(os.path.join(proc_dir,"tfidf_vectorizer.pkl"))
        log.info("      TF-IDF matrices saved.")
    else:
        log.info("[6/7] TF-IDF skipped.")

    # 7. Labels
    log.info("[7/7] Encoding labels ...")
    y_train_ver = vr_train["label"].values
    y_val_ver   = vr_val  ["label"].values
    y_test_ver  = vr_test ["label"].values
    y_train_mc, le = encode_labels(train_df)
    y_val_mc       = _apply_le(val_df,  le)
    y_test_mc      = _apply_le(test_df, le)
    for fname, arr in [
        ("y_train_ver",y_train_ver),("y_val_ver",y_val_ver),("y_test_ver",y_test_ver),
        ("y_train_mc", y_train_mc), ("y_val_mc", y_val_mc), ("y_test_mc", y_test_mc),
    ]:
        np.save(os.path.join(proc_dir, f"{fname}.npy"), arr)
    joblib.dump(le, os.path.join(proc_dir,"label_encoder.pkl"))
    log.info("      Labels saved.")

    log.info("="*60)
    log.info("RACE Preprocessing Pipeline  DONE")
    log.info("Output: %s", os.path.abspath(proc_dir))
    log.info("="*60)

    return dict(
        train_df=train_df, val_df=val_df, test_df=test_df,
        vr_train=vr_train, vr_val=vr_val, vr_test=vr_test,
        X_train_ohe=X_train_ohe, X_val_ohe=X_val_ohe, X_test_ohe=X_test_ohe,
        lex_train=lex_train, lex_val=lex_val, lex_test=lex_test,
        y_train_ver=y_train_ver, y_val_ver=y_val_ver, y_test_ver=y_test_ver,
        y_train_mc=y_train_mc,  y_val_mc=y_val_mc,  y_test_mc=y_test_mc,
        ohe_enc=ohe_enc, le=le,
    )


# ════════════════════════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════════════════════════

def load_processed(proc_dir=PROC_DIR):
    return dict(
        X_train_ohe = sp.load_npz(os.path.join(proc_dir,"X_train_ohe.npz")),
        X_val_ohe   = sp.load_npz(os.path.join(proc_dir,"X_val_ohe.npz")),
        X_test_ohe  = sp.load_npz(os.path.join(proc_dir,"X_test_ohe.npz")),
        lex_train   = np.load(os.path.join(proc_dir,"lex_train.npy")),
        lex_val     = np.load(os.path.join(proc_dir,"lex_val.npy")),
        lex_test    = np.load(os.path.join(proc_dir,"lex_test.npy")),
        y_train_ver = np.load(os.path.join(proc_dir,"y_train_ver.npy")),
        y_val_ver   = np.load(os.path.join(proc_dir,"y_val_ver.npy")),
        y_test_ver  = np.load(os.path.join(proc_dir,"y_test_ver.npy")),
        y_train_mc  = np.load(os.path.join(proc_dir,"y_train_mc.npy")),
        y_val_mc    = np.load(os.path.join(proc_dir,"y_val_mc.npy")),
        y_test_mc   = np.load(os.path.join(proc_dir,"y_test_mc.npy")),
        ohe_enc     = OneHotTextEncoder.load(os.path.join(proc_dir,"ohe_vectorizer.pkl")),
        le          = joblib.load(os.path.join(proc_dir,"label_encoder.pkl")),
        train_df    = pd.read_csv(os.path.join(proc_dir,"train_clean.csv")),
        val_df      = pd.read_csv(os.path.join(proc_dir,"val_clean.csv")),
        test_df     = pd.read_csv(os.path.join(proc_dir,"test_clean.csv")),
        vr_train    = pd.read_csv(os.path.join(proc_dir,"vr_train.csv")),
        vr_val      = pd.read_csv(os.path.join(proc_dir,"vr_val.csv")),
        vr_test     = pd.read_csv(os.path.join(proc_dir,"vr_test.csv")),
    )


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    run_preprocessing_pipeline()