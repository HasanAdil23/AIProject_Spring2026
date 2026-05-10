# RACE — Intelligent Reading Comprehension & Quiz Generation System

**Course:** Artificial Intelligence — BS(CS) Spring 2026  
**Institution:** FAST-NUCES Islamabad

---

## Project Overview

Two-model AI pipeline on the [RACE dataset](https://huggingface.co/datasets/race):

| Component | Owner | Description |
|-----------|-------|-------------|
| Model A Traditional (LR, SVM, NB) | Member 1 | Answer verification |
| **Model A Ensemble** | **Member 2** | Soft-vote + stacking over Member 1's models |
| **Model B Distractor Ranker** | **Member 2** | Generates 3 plausible wrong options |
| **Model B Hint Scorer** | **Member 2** | Extracts graduated hints from passage |
| **UI (all 4 screens)** | **Both** | Streamlit app |

---

## Setup

```bash
# 1. Clone / unzip project
cd race_rc_project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download RACE dataset from Kaggle
#    Place train.csv in data/raw/train.csv
```

---

## Run Order

```bash
# Step 1 — Preprocessing (run once — Member 1's script)
python src/preprocessing.py

# Step 2 — Member 1's Model A traditional models
#   (already done — pkl files in models/model_a/traditional/)

# Step 3 — Member 2: Build ensemble on top of Model A
python src/model_a_ensemble.py

# Step 4 — Member 2: Train Model B (distractor + hint)
python src/model_b_train.py

# Step 5 — Launch UI
streamlit run ui/app.py
```

---

## File Structure

```
race_rc_project/
├── data/
│   ├── raw/            ← RACE CSV files (train.csv → auto-split)
│   └── processed/      ← OHE matrices, feature arrays, label arrays
├── models/
│   ├── model_a/traditional/
│   │   ├── logistic_regression.pkl      ← Member 1
│   │   ├── svm_linear.pkl               ← Member 1
│   │   ├── naive_bayes_qtype.pkl        ← Member 1
│   │   ├── naive_bayes_qtype_le.pkl     ← Member 1
│   │   ├── model_a_results.csv          ← Member 1
│   │   ├── svm_calibrated.pkl           ← Member 2 (ensemble)
│   │   ├── soft_vote_ensemble.pkl       ← Member 2 (ensemble)
│   │   ├── stacking_ensemble.pkl        ← Member 2 (ensemble)
│   │   └── ensemble_results.csv         ← Member 2 (ensemble)
│   └── model_b/traditional/
│       ├── lr_distractor.pkl            ← Member 2
│       ├── rf_distractor.pkl            ← Member 2
│       ├── lr_hint.pkl                  ← Member 2
│       ├── model_b.pkl                  ← Member 2 (full wrapper)
│       └── model_b_results.csv          ← Member 2
├── src/
│   ├── preprocessing.py        ← Member 1
│   ├── model_a_train.py        ← Member 1
│   ├── model_a_ensemble.py     ← Member 2 ← YOU ARE HERE
│   ├── model_b_train.py        ← Member 2 ← YOU ARE HERE
│   └── inference.py            ← Member 2 (wires both)
├── ui/
│   └── app.py                  ← Both members
├── requirements.txt
└── README.md
```

---

## Model B — What It Does

**Distractor Ranker:**
1. Extracts candidate words/phrases from the passage (frequency-based, no NLP tools)
2. Builds 8 features per candidate: cosine similarity to answer, passage frequency, character overlap, etc.
3. Trains Logistic Regression + Random Forest to score candidates
4. Applies diversity penalty so the 3 distractors are distinct

**Hint Scorer:**
1. Splits article into sentences
2. Builds 6 features per sentence: cosine(sentence, question), cosine(sentence, answer), Jaccard overlap, position, length
3. Trains Logistic Regression to rank sentences by relevance
4. Returns top-3 sentences as graduated hints

**Ensemble (Model A):**
- Soft-vote: averages LR + calibrated SVM probabilities
- Stacking: trains a meta-LR on base model outputs

---

## Evaluation Metrics

| Model | Metrics |
|-------|---------|
| Model A (verifier) | Accuracy, Macro F1, Exact Match, Precision, Recall |
| Model A (ensemble) | Same + comparison vs individual models |
| Model B (distractor) | Accuracy, Precision, Recall, F1, Confusion Matrix |
| Model B (hint) | Precision (overlap with gold sentence), F1 |

---

## UI Screens

| Screen | Description |
|--------|-------------|
| 📄 Article Input | Paste passage or load random RACE sample |
| 📝 Quiz View | 4-option MCQ, colour-coded feedback, Model A verification |
| 💡 Hint Panel | Graduated hints, locked until revealed, answer reveal after all hints |
| 📊 Analytics Dashboard | Per-model metrics, session log, CSV export |

---

## Notes
- All models trainable on CPU or Google Colab T4 (no >24 GB VRAM required)
- Inference for one article + question < 10 seconds
- `.pkl` files go via Google Drive; code files via GitHub
- Generated questions must not be used in real exam settings without human review
