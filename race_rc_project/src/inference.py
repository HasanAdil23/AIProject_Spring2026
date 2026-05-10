"""
inference.py
============
Unified Inference API — wires Model A (verifier) + Model B (distractor/hint)

Usage (from UI or tests):
    from src.inference import RaceInferenceEngine
    engine = RaceInferenceEngine()
    result = engine.run(article, question, correct_answer)
"""

import os, time, logging, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC    = os.path.join(ROOT, "data", "processed")
MODEL_A = os.path.join(ROOT, "models", "model_a", "traditional")
MODEL_B = os.path.join(ROOT, "models", "model_b", "traditional")


# ── Lazy loader — only loads each model once ──────────────────────────────────

class _LazyLoader:
    _cache = {}

    @classmethod
    def load(cls, path):
        if path not in cls._cache:
            cls._cache[path] = joblib.load(path)
        return cls._cache[path]


# ════════════════════════════════════════════════════════════════════════════════
# TEXT HELPERS  (duplicated here so inference.py is self-contained)
# ════════════════════════════════════════════════════════════════════════════════

import re, string
_PUNCT = str.maketrans(string.punctuation, " "*len(string.punctuation))
_STOP  = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","have","has","had",
    "do","does","did","will","would","could","should","i","you","he","she",
    "we","they","it","this","that","not","so","as","if","its","all","just",
}

def _clean(text):
    return " ".join(str(text).lower().translate(_PUNCT).split())

def _tok(text):
    return [w for w in _clean(text).split() if len(w)>1 and w not in _STOP]

def _ohe_vec(text, vocab):
    v = np.zeros(len(vocab), dtype=np.float32)
    for w in _tok(text):
        if w in vocab:
            v[vocab[w]] = 1.0
    return v

def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a,b)/(na*nb)) if na and nb else 0.0


# ════════════════════════════════════════════════════════════════════════════════
# MODEL A — VERIFIER
# ════════════════════════════════════════════════════════════════════════════════

class ModelAVerifier:
    """
    Uses the soft-vote ensemble (LR + calibrated SVM) from Member 2's ensemble,
    falling back to LR alone if ensemble not trained yet.
    """

    def __init__(self):
        self._model   = None
        self._ohe_vec = None

    def _load(self):
        if self._model is not None:
            return
        # Try ensemble first, then fallback to LR
        ens_path = os.path.join(MODEL_A, "soft_vote_ensemble.pkl")
        lr_path  = os.path.join(MODEL_A, "logistic_regression.pkl")
        if os.path.exists(ens_path):
            self._model = _LazyLoader.load(ens_path)
            log.info("ModelA: loaded soft-vote ensemble.")
        elif os.path.exists(lr_path):
            self._model = _LazyLoader.load(lr_path)
            log.info("ModelA: loaded LR fallback.")
        else:
            raise FileNotFoundError("No Model A pkl found in " + MODEL_A)

        ohe_path = os.path.join(PROC, "ohe_vectorizer.pkl")
        if os.path.exists(ohe_path):
            self._ohe_vec = _LazyLoader.load(ohe_path)
        else:
            log.warning("OHE vectorizer not found — verifier will use dummy scores.")

    def _make_feature_text(self, article, question, option):
        return f"{article} {article} {question} {option}"

    def verify(self, article: str, question: str, option: str) -> dict:
        """
        Returns:
            is_correct (bool), confidence (float 0-1), latency_ms (float)
        """
        self._load()
        t0 = time.perf_counter()

        if self._ohe_vec is None:
            # Dummy path — no vectorizer available
            return {"is_correct": False, "confidence": 0.5,
                    "latency_ms": 0.0, "error": "No vectorizer"}

        combined = self._make_feature_text(article, question, option)
        # Transform text
        vec = self._ohe_vec
        if hasattr(vec, '_vec'):
            X = vec._vec.transform([combined])
        else:
            X = vec.transform([combined])

        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(X)[0]
            pred  = int(proba.argmax())
            conf  = float(proba.max())
        else:
            pred = int(self._model.predict(X)[0])
            conf = 1.0

        latency = (time.perf_counter() - t0) * 1000
        return {"is_correct": bool(pred == 1),
                "confidence": round(conf, 4),
                "latency_ms": round(latency, 2)}

    def verify_all_options(self, article: str, question: str,
                            options: dict) -> dict:
        """
        options: {"A": text, "B": text, "C": text, "D": text}
        Returns best predicted option label.
        """
        scores = {}
        for label, text in options.items():
            r = self.verify(article, question, text)
            scores[label] = r["confidence"] if r["is_correct"] else 1 - r["confidence"]
        best = max(scores, key=scores.get)
        return {"predicted": best, "scores": scores}


# ════════════════════════════════════════════════════════════════════════════════
# MODEL B — DISTRACTOR + HINT
# ════════════════════════════════════════════════════════════════════════════════

class ModelBGenerator:
    def __init__(self):
        self._model_b = None

    def _load(self):
        if self._model_b is not None:
            return
        path = os.path.join(MODEL_B, "model_b.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError("model_b.pkl not found. Run model_b_train.py first.")
        self._model_b = _LazyLoader.load(path)
        log.info("ModelB: loaded from %s", path)

    def generate(self, article: str, question: str,
                 correct_answer: str, n_hints: int = 3) -> dict:
        """
        Returns:
            distractors: list[str] — 3 wrong options
            hints:       list[str] — graduated hints
            latency_ms:  float
        """
        self._load()
        t0 = time.perf_counter()
        distractors, hints = self._model_b.generate(
            article, question, correct_answer, n_hints)
        latency = (time.perf_counter() - t0) * 1000
        return {"distractors": distractors,
                "hints": hints,
                "latency_ms": round(latency, 2)}


# ════════════════════════════════════════════════════════════════════════════════
# COMBINED ENGINE
# ════════════════════════════════════════════════════════════════════════════════

class RaceInferenceEngine:
    """
    Single entry point for the UI layer.

    Usage:
        engine  = RaceInferenceEngine()
        result  = engine.run(article, question, correct_answer)
        # result["distractors"], result["hints"], result["verifier_ready"]
    """

    def __init__(self):
        self.verifier  = ModelAVerifier()
        self.generator = ModelBGenerator()

    def run(self, article: str, question: str, correct_answer: str,
            n_hints: int = 3) -> dict:
        """Full pipeline: generate distractors + hints."""
        t0 = time.perf_counter()
        gen = self.generator.generate(article, question, correct_answer, n_hints)
        total_ms = (time.perf_counter() - t0) * 1000

        return {
            "distractors"   : gen["distractors"],
            "hints"         : gen["hints"],
            "model_b_ms"    : gen["latency_ms"],
            "total_ms"      : round(total_ms, 2),
            "verifier_ready": True,
        }

    def check_answer(self, article: str, question: str,
                     chosen_option_text: str) -> dict:
        """Called when user clicks 'Check' in the UI."""
        return self.verifier.verify(article, question, chosen_option_text)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = RaceInferenceEngine()

    sample_article = (
        "The Amazon rainforest, also known as Amazonia, is a moist broadleaf "
        "tropical rainforest in the Amazon biome that covers most of the "
        "Amazon basin of South America. This basin encompasses 7,000,000 km² "
        "and the rainforest itself covers about 5,500,000 km², representing "
        "over half of the planet's remaining rainforests."
    )
    sample_question = "What is another name for the Amazon rainforest?"
    correct = "Amazonia"

    print("Running inference engine ...")
    result = engine.run(sample_article, sample_question, correct)
    print("Distractors:", result["distractors"])
    print("Hints:")
    for i, h in enumerate(result["hints"], 1):
        print(f"  H{i}: {h[:100]}")
    print(f"Total latency: {result['total_ms']:.1f} ms")
