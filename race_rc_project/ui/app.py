"""
app.py  —  Streamlit UI
========================
4 required screens:
  Screen 1  Article Input
  Screen 2  Question & Answer Quiz View
  Screen 3  Hint Panel
  Screen 4  Developer / Analytics Dashboard

Run:
    cd race_rc_project
    streamlit run ui/app.py
"""

import os, sys, time, csv, json
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RACE — RC & Quiz System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 800;
        color: #1a3a6b; margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #555; font-size: 1rem; margin-bottom: 1.5rem;
    }
    .option-btn {
        border: 2px solid #ccc; border-radius: 10px;
        padding: 12px 18px; margin: 6px 0;
        cursor: pointer; font-size: 1rem;
        background: white; width: 100%;
        text-align: left;
    }
    .correct-ans   { background:#d4edda; border-color:#28a745; color:#155724; border-radius:10px; padding:10px; }
    .incorrect-ans { background:#f8d7da; border-color:#dc3545; color:#721c24; border-radius:10px; padding:10px; }
    .hint-box      { background:#fff3cd; border-left:4px solid #ffc107;
                     padding:12px 16px; margin:8px 0; border-radius:4px; }
    .metric-card   { background:#f8f9fa; border-radius:10px; padding:16px;
                     text-align:center; box-shadow:0 1px 4px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ────────────────────────────────────────────────────
DEFAULTS = {
    "screen"         : "article_input",
    "article"        : "",
    "question"       : "",
    "correct_answer" : "",
    "options"        : {},     # {"A": text, "B": text, "C": text, "D": text}
    "correct_label"  : "A",
    "distractors"    : [],
    "hints"          : [],
    "selected_option": None,
    "checked"        : False,
    "hints_used"     : 0,
    "session_log"    : [],     # list of result dicts for dashboard
    "model_a_stats"  : {"correct": 0, "total": 0, "latencies": []},
    "model_b_stats"  : {"precision": [], "recall": [], "f1": [], "latencies": []},
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Load engine (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models …")
def load_engine():
    try:
        from src.inference import RaceInferenceEngine
        return RaceInferenceEngine(), None
    except Exception as e:
        return None, str(e)

engine, engine_error = load_engine()

# ── Sample RACE rows (fallback when no CSV available) ─────────────────────────
SAMPLES = [
    {
        "article": (
            "The Amazon rainforest covers about 5.5 million km² across nine "
            "countries in South America. It is home to an estimated 390 billion "
            "individual trees and 16,000 species. The forest plays a crucial role "
            "in regulating the Earth's climate by absorbing large amounts of "
            "carbon dioxide. Deforestation threatens the habitat of countless "
            "species and may accelerate global climate change."
        ),
        "question": "What is one major role of the Amazon rainforest for the planet?",
        "correct":  "Regulating the Earth's climate by absorbing carbon dioxide",
        "A": "Regulating the Earth's climate by absorbing carbon dioxide",
        "B": "Producing most of the world's fresh water supply",
        "C": "Providing timber resources for global construction",
        "D": "Generating renewable electricity for South America",
    },
    {
        "article": (
            "Marie Curie was a Polish-born physicist and chemist who conducted "
            "pioneering research on radioactivity. She was the first woman to win "
            "a Nobel Prize, and the only person to win Nobel Prizes in two "
            "different sciences — Physics in 1903 and Chemistry in 1911. "
            "Her discoveries of polonium and radium are among the most important "
            "in the history of science."
        ),
        "question": "What made Marie Curie unique among Nobel Prize winners?",
        "correct":  "She won Nobel Prizes in two different sciences",
        "A": "She was the first scientist to study radioactivity",
        "B": "She won Nobel Prizes in two different sciences",
        "C": "She discovered more elements than any other scientist",
        "D": "She was the first person to split the atom",
    },
]

def load_random_sample():
    import random
    # Try loading from CSV first
    csv_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed", "val_clean.csv"
    )
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, nrows=500)
            row = df.sample(1).iloc[0]
            opts = {"A": str(row.get("A","")), "B": str(row.get("B","")),
                    "C": str(row.get("C","")), "D": str(row.get("D",""))}
            correct_lbl = str(row.get("answer","A")).strip().upper()
            return {
                "article": str(row.get("article", "")),
                "question": str(row.get("question", "")),
                "correct": str(row.get(correct_lbl,"")),
                "correct_label": correct_lbl,
                **opts
            }
        except Exception:
            pass
    # Fallback to hardcoded samples
    s = random.choice(SAMPLES)
    return {**s, "correct_label": "A"}


# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR — NAVIGATION
# ════════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🎓 RACE Quiz System")
    st.markdown("AI · BS(CS) Spring 2026 · FAST")
    st.divider()
    screen = st.radio("Navigate", [
        "📄  Article Input",
        "📝  Quiz View",
        "💡  Hint Panel",
        "📊  Analytics Dashboard",
    ], key="nav_radio")
    st.divider()
    if engine_error:
        st.error(f"⚠️ Models not loaded:\n{engine_error}")
        st.info("Run preprocessing.py and model_b_train.py first.")
    else:
        st.success("✅ Models loaded")

    st.markdown("---")
    if st.button("🔄 Reset Session"):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v if not isinstance(v, list) else []
        st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# SCREEN 1 — ARTICLE INPUT
# ════════════════════════════════════════════════════════════════════════════════

if "Article Input" in screen:
    st.markdown('<div class="main-header">📄 Article Input</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Paste a reading passage or load a RACE sample to begin.</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🎲 Load Random RACE Sample", use_container_width=True):
            sample = load_random_sample()
            st.session_state.article        = sample["article"]
            st.session_state.question       = sample["question"]
            st.session_state.correct_answer = sample["correct"]
            st.session_state.correct_label  = sample.get("correct_label", "A")
            st.session_state.options = {
                "A": sample.get("A",""), "B": sample.get("B",""),
                "C": sample.get("C",""), "D": sample.get("D","")
            }
            st.session_state.checked   = False
            st.session_state.hints_used = 0
            st.session_state.distractors = []
            st.session_state.hints = []
            st.rerun()

    with col1:
        article = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=250,
            placeholder="Paste your reading passage here …",
            key="article_input_area"
        )
        question = st.text_input(
            "Question",
            value=st.session_state.question,
            placeholder="Enter a comprehension question …",
            key="question_input"
        )
        correct_answer = st.text_input(
            "Correct Answer",
            value=st.session_state.correct_answer,
            placeholder="Enter the correct answer …",
            key="correct_answer_input"
        )

    # Validation
    if not article.strip():
        st.info("👆 Paste a passage or click 'Load Random RACE Sample' to start.")
    else:
        st.markdown(f"**Word count:** {len(article.split())} words")

    if st.button("🚀 Generate Quiz (Run Models A + B)", type="primary",
                 disabled=(not article.strip() or not question.strip()
                           or not correct_answer.strip())):
        if engine is None:
            st.error("Models not loaded. Check the sidebar for errors.")
        else:
            with st.spinner("Running AI models …"):
                try:
                    t0 = time.perf_counter()
                    result = engine.run(article, question, correct_answer, n_hints=3)
                    elapsed = (time.perf_counter() - t0) * 1000

                    st.session_state.article        = article
                    st.session_state.question       = question
                    st.session_state.correct_answer = correct_answer
                    st.session_state.distractors    = result["distractors"]
                    st.session_state.hints          = result["hints"]
                    st.session_state.checked        = False
                    st.session_state.hints_used     = 0
                    st.session_state.selected_option = None

                    # Build options dict — shuffle correct in random position
                    import random
                    labels = ["A","B","C","D"]
                    pos    = random.randint(0, 3)
                    dist   = result["distractors"][:3]
                    while len(dist) < 3:
                        dist.append("[No distractor]")
                    all_opts = dist[:pos] + [correct_answer] + dist[pos:]
                    st.session_state.options = {
                        lbl: txt for lbl, txt in zip(labels, all_opts)
                    }
                    correct_lbl = labels[pos]
                    st.session_state.correct_label = correct_lbl

                    # Log for dashboard
                    st.session_state.model_b_stats["latencies"].append(elapsed)
                    st.session_state.session_log.append({
                        "timestamp"    : datetime.now().strftime("%H:%M:%S"),
                        "question"     : question[:60],
                        "distractors"  : "; ".join(dist),
                        "latency_ms"   : round(elapsed, 1),
                    })

                    st.success(f"✅ Quiz generated in {elapsed:.0f} ms! Navigate to Quiz View.")
                except Exception as e:
                    st.error(f"Model error: {e}")
                    st.info("Make sure preprocessing.py and model_b_train.py have been run.")


# ════════════════════════════════════════════════════════════════════════════════
# SCREEN 2 — QUIZ VIEW
# ════════════════════════════════════════════════════════════════════════════════

elif "Quiz View" in screen:
    st.markdown('<div class="main-header">📝 Question & Answer Quiz</div>',
                unsafe_allow_html=True)

    if not st.session_state.question:
        st.warning("No quiz loaded yet. Go to **Article Input** first.")
    else:
        st.markdown(f"### 📖 Passage")
        with st.expander("Show passage", expanded=False):
            st.write(st.session_state.article)

        st.markdown(f"### ❓ {st.session_state.question}")
        st.markdown("---")
        st.markdown("**Select your answer:**")

        options = st.session_state.options
        if not options:
            st.warning("No options generated. Go to Article Input and run the models.")
        else:
            # Radio button selection
            opt_labels = list(options.keys())
            opt_texts  = [f"**{lbl}.**  {txt}" for lbl, txt in options.items()]
            selected_idx = st.radio(
                "Options", range(len(opt_labels)),
                format_func=lambda i: opt_texts[i],
                key="quiz_radio",
                index=None,
            )
            if selected_idx is not None:
                st.session_state.selected_option = opt_labels[selected_idx]

            col1, col2 = st.columns([1, 3])
            with col1:
                check_clicked = st.button(
                    "✅ Check Answer", type="primary",
                    disabled=(st.session_state.selected_option is None)
                )

            if check_clicked and st.session_state.selected_option:
                chosen_lbl  = st.session_state.selected_option
                chosen_text = options[chosen_lbl]
                correct_lbl = st.session_state.correct_label

                # Call Model A verifier
                if engine:
                    with st.spinner("Verifying …"):
                        ver = engine.check_answer(
                            st.session_state.article,
                            st.session_state.question,
                            chosen_text
                        )
                    is_correct_model = ver.get("is_correct", False)
                    latency = ver.get("latency_ms", 0)
                    st.session_state.model_a_stats["total"] += 1
                    st.session_state.model_a_stats["latencies"].append(latency)
                else:
                    # Fallback: use label comparison
                    is_correct_model = (chosen_lbl == correct_lbl)

                is_correct = (chosen_lbl == correct_lbl)
                st.session_state.checked = True

                # Update accuracy counter
                if is_correct:
                    st.session_state.model_a_stats["correct"] += 1

                # Show result
                if is_correct:
                    st.markdown(
                        f'<div class="correct-ans">✅ <b>Correct!</b> '
                        f'<b>{chosen_lbl}. {chosen_text}</b> is the right answer.</div>',
                        unsafe_allow_html=True
                    )
                else:
                    correct_text = options.get(correct_lbl, "")
                    st.markdown(
                        f'<div class="incorrect-ans">❌ <b>Incorrect.</b> '
                        f'You chose <b>{chosen_lbl}</b>. '
                        f'The correct answer was <b>{correct_lbl}. {correct_text}</b></div>',
                        unsafe_allow_html=True
                    )

            # Show which are distractors (after checking)
            if st.session_state.checked:
                st.markdown("---")
                st.markdown("**Option breakdown:**")
                for lbl, txt in options.items():
                    if lbl == st.session_state.correct_label:
                        st.markdown(f"- **{lbl}. {txt}** ✅ *Correct answer*")
                    else:
                        st.markdown(f"- **{lbl}. {txt}** 🤖 *AI-generated distractor*")
                st.caption("⚠️ AI-generated content — may contain errors. Not for real exam use.")


# ════════════════════════════════════════════════════════════════════════════════
# SCREEN 3 — HINT PANEL
# ════════════════════════════════════════════════════════════════════════════════

elif "Hint Panel" in screen:
    st.markdown('<div class="main-header">💡 Hint Panel</div>',
                unsafe_allow_html=True)

    if not st.session_state.hints:
        st.warning("No hints generated yet. Go to **Article Input** and run the models first.")
    else:
        st.markdown(f"**Question:** {st.session_state.question}")
        st.markdown("---")
        hints_used = st.session_state.hints_used
        hints      = st.session_state.hints

        hint_labels = ["🌱 General Clue", "🔍 More Specific", "🎯 Near-Explicit"]

        for i in range(len(hints)):
            label = hint_labels[i] if i < len(hint_labels) else f"Hint {i+1}"
            if i < hints_used:
                st.markdown(
                    f'<div class="hint-box"><b>{label}:</b> {hints[i]}</div>',
                    unsafe_allow_html=True
                )
            else:
                if i == hints_used:
                    if st.button(f"👁️ Reveal {label}", key=f"hint_btn_{i}"):
                        st.session_state.hints_used += 1
                        st.rerun()
                else:
                    st.markdown(
                        f'<div style="background:#eee;padding:10px;border-radius:4px;'
                        f'margin:6px 0;color:#999;">{label}: 🔒 Locked</div>',
                        unsafe_allow_html=True
                    )

        st.markdown("---")
        # Reveal answer only after all hints used
        if hints_used >= len(hints):
            if st.button("🏆 Reveal Answer", type="primary"):
                st.success(
                    f"**Correct Answer:** {st.session_state.correct_answer}"
                )
        else:
            st.caption(f"Reveal all {len(hints)} hints to unlock the answer.")

        # Progress
        st.progress(hints_used / max(len(hints), 1),
                    text=f"Hints used: {hints_used} / {len(hints)}")


# ════════════════════════════════════════════════════════════════════════════════
# SCREEN 4 — ANALYTICS DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════

elif "Analytics" in screen:
    st.markdown('<div class="main-header">📊 Analytics Dashboard</div>',
                unsafe_allow_html=True)

    # ── Model A metrics ───────────────────────────────────────────────────────
    st.subheader("Model A — Verifier Performance")
    ma = st.session_state.model_a_stats
    total   = ma["total"]
    correct = ma["correct"]
    acc     = correct / total if total > 0 else 0.0
    avg_lat = np.mean(ma["latencies"]) if ma["latencies"] else 0.0

    # Load Member 1's results CSV
    results_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "model_a", "traditional", "model_a_results.csv"
    )
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        st.dataframe(results_df, use_container_width=True)
    else:
        st.info("model_a_results.csv not found — showing live session stats only.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Session Checks", total)
    with col2:
        st.metric("Session Accuracy", f"{acc:.2%}")
    with col3:
        st.metric("Avg Latency (ms)", f"{avg_lat:.1f}")
    with col4:
        ensemble_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models", "model_a", "traditional", "ensemble_results.csv"
        )
        if os.path.exists(ensemble_path):
            ens_df = pd.read_csv(ensemble_path)
            best_f1 = ens_df["MacroF1"].max() if "MacroF1" in ens_df.columns else 0
            st.metric("Best Ensemble F1", f"{best_f1:.4f}")
        else:
            st.metric("Ensemble Status", "Not trained")

    # Ensemble results if available
    if os.path.exists(ensemble_path):
        st.subheader("Ensemble Results")
        st.dataframe(pd.read_csv(ensemble_path), use_container_width=True)

    st.divider()

    # ── Model B metrics ───────────────────────────────────────────────────────
    st.subheader("Model B — Distractor & Hint Performance")
    mb = st.session_state.model_b_stats
    mb_lat = np.mean(mb["latencies"]) if mb["latencies"] else 0.0

    model_b_res_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "model_b", "traditional", "model_b_results.csv"
    )
    if os.path.exists(model_b_res_path):
        mb_df = pd.read_csv(model_b_res_path)
        st.dataframe(mb_df, use_container_width=True)
        # Bar chart
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 4))
            x = np.arange(len(mb_df))
            w = 0.2
            for i, (m, c) in enumerate(zip(
                ["Accuracy","Precision","Recall","F1"],
                ["#4C72B0","#DD8452","#55A868","#C44E52"]
            )):
                if m in mb_df.columns:
                    ax.bar(x + i*w, mb_df[m], w, label=m, color=c, alpha=0.85)
            ax.set_xticks(x + w*1.5)
            ax.set_xticklabels(mb_df["Model"], rotation=15, ha="right")
            ax.set_ylim(0, 1)
            ax.set_ylabel("Score")
            ax.legend()
            ax.set_title("Model B Performance")
            fig.tight_layout()
            st.pyplot(fig)
        except Exception:
            pass
    else:
        st.info("Run model_b_train.py to see Model B results here.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Avg Model B Latency (ms)", f"{mb_lat:.1f}")
    with col2:
        st.metric("Quizzes Generated", len(st.session_state.session_log))

    st.divider()

    # ── Session log ────────────────────────────────────────────────────────────
    st.subheader("Session Log")
    if st.session_state.session_log:
        log_df = pd.DataFrame(st.session_state.session_log)
        st.dataframe(log_df, use_container_width=True)

        # Export button
        csv_str = log_df.to_csv(index=False)
        st.download_button(
            label="📥 Export Session to CSV",
            data=csv_str,
            file_name=f"race_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No session data yet. Generate a quiz to populate this log.")

    st.divider()
    st.caption("⚠️ AI-generated content. For educational purposes only. Not validated for real exam deployment.")
