"""Adaptive Tutor demo.   Run from the project root:   streamlit run app/streamlit_app.py

Tab 1  Practice: the tutor picks the next skill from your answers (BKT belief + a teaching policy).
Tab 2  Policies: simulated-classroom results from run_simulation.py.
Tab 3  Learners: the segments from run_clustering.py.
Tab 4  Models: the headline results table.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from tutor.config import load_config
from tutor.policy.heuristics import STRATEGIES, select
from tutor.policy.session import Session
from tutor.simulator.student_sim import skill_table

st.set_page_config(page_title="Adaptive Tutor", layout="wide")
cfg = load_config()
res = cfg["paths"]["results_table"].parent
pc = cfg["policy"]

st.title("Adaptive Tutor")
st.caption("Knowledge tracing + recommender + teaching policy, built on ASSISTments data.")

params = res / "bkt_params.csv"
tab_a, tab_b, tab_c, tab_d = st.tabs(["Practice", "Policies", "Learners", "Models"])

with tab_a:
    if not params.exists():
        st.warning("Run `python scripts/run_mastery.py` first (it writes results/bkt_params.csv).")
    else:
        table, prereq = skill_table(params, pc["n_skills"], cfg["seed"])
        left, right = st.columns([1, 2])
        with left:
            strategy = st.selectbox("Teaching policy", STRATEGIES, index=0,
                                    help="weakest = lowest belief first; curriculum = prerequisite order")
            fade = st.slider("Belief fade per step (forgetting-aware tutor)", 0.0, 0.05, 0.0, 0.005)
            mode = st.radio("Who answers?", ["I answer", "Simulated student"], horizontal=True)
            if st.button("Restart session") or "sess" not in st.session_state \
                    or st.session_state.get("cfg_key") != (strategy, fade, mode):
                st.session_state.sess = Session(table, prereq, pc["mastery_threshold"], pc["horizon"], fade)
                st.session_state.cfg_key = (strategy, fade, mode)
                st.session_state.rng = np.random.RandomState(cfg["seed"])
                st.session_state.known = st.session_state.rng.rand(len(table)) < table["L0"].to_numpy()
                st.session_state.next = None
            sess = st.session_state.sess
            if st.session_state.next is None:
                st.session_state.next = int(select(sess, strategy, st.session_state.rng)[0])
            k = st.session_state.next
            sid = int(table.loc[k, "skill_id"])
            st.subheader(f"Next: skill {sid}")
            st.write(f"Chance you answer correctly: **{sess.p_correct(k):.0%}**")
            if mode == "I answer":
                c1, c2 = st.columns(2)
                got = None
                if c1.button("I got it right"):
                    got = True
                if c2.button("I got it wrong"):
                    got = False
            else:
                got = None
                if st.button("Simulate next answer"):
                    rng, known = st.session_state.rng, st.session_state.known
                    p = 1 - table.loc[k, "S"] if known[k] else table.loc[k, "G"]
                    got = bool(rng.rand() < p)
                    if not known[k] and rng.rand() < table.loc[k, "T"]:
                        known[k] = True
            if got is not None:
                sess.update(k, got)
                st.session_state.next = None
                st.rerun()
            st.write(f"Questions so far: {sess.t}")
        with right:
            df = pd.DataFrame({"skill": table["skill_id"].astype(int).astype(str), "belief": sess.belief[0]})
            st.bar_chart(df.set_index("skill"), y="belief", height=300)
            st.caption(f"Mastered (belief >= {pc['mastery_threshold']}): "
                       f"{int(sess.mastered_belief().sum())} of {sess.K}")
            if sess.history:
                h = pd.DataFrame(sess.history, columns=["question", "skill", "correct"])
                h["skill"] = h["skill"].map(lambda i: int(table.loc[i, "skill_id"]))
                st.dataframe(h.iloc[::-1], hide_index=True, height=220)

with tab_b:
    f = res / "policy_results.csv"
    if f.exists():
        d = pd.read_csv(f)
        piv = d.pivot(index="model", columns="dataset", values="mastery_mean").sort_values("simulator:base", ascending=False)
        st.write("Share of skills truly mastered after a 40-question session (simulated students).")
        st.dataframe(piv.round(3))
        st.bar_chart(piv)
    else:
        st.info("Run `python scripts/run_simulation.py`.")

with tab_c:
    f = res / "cluster_profiles.csv"
    if f.exists():
        st.dataframe(pd.read_csv(f).round(3))
    else:
        st.info("Run `python scripts/run_clustering.py`.")

with tab_d:
    f = cfg["paths"]["results_table"]
    if f.exists():
        t = pd.read_csv(f)
        show = t[t["auc_mean"].notna()].sort_values("auc_mean", ascending=False)
        st.dataframe(show[["phase", "model", "dataset", "protocol", "auc_mean", "logloss_mean", "ece_mean"]].round(4),
                     hide_index=True)
    else:
        st.info("No results yet.")
