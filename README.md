# Adaptive Tutor

Knowledge-aware personalised learning: predict whether a student answers the next question correctly, estimate per-skill mastery, and choose the next question to maximise learning. AIML semester project (BAI, Semester 3), designed to grow through Deep Learning, NLP and CV, LLMs and Agentic AI.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Data
Download the ASSISTments 2009-2010 skill builder CSV and save it as `data/raw/skill_builder_data.csv`.
Data is not stored in this repository.

## Phase 1
```powershell
pytest
python scripts/prepare_data.py
```
Outputs: `data/interim/clean.csv`, `data/processed/student_splits.csv`, `results/audit_report.json`.

## Rules
- Features use only earlier interactions (no leakage).
- No student appears in more than one split.
- One seed (`configs/config.yaml`), one results table (`results/results_table.csv`).

## Phase 2
```powershell
python -m pytest
python scripts/run_baselines.py
```
Builds past-only features, runs five baselines (majority, per-student mean, per-skill mean, per-problem mean, PFA) with student-level 5-fold CV, and appends one row per model to `results/results_table.csv`. The holdout students are not used until the final evaluation. Then open `notebooks/02_baselines_features.ipynb`.

## Phase 3
```powershell
python -m pytest
python scripts/train_models.py            # add --with-rbf for the slow RBF SVM
```
Compares logistic regression, decision tree, random forest, bagged trees, AdaBoost, histogram gradient boosting, calibrated linear SVM and a small MLP with the same student-level 5-fold CV. Appends to `results/results_table.csv`, writes `results/feature_importance.csv` and `results/oof_best_model.csv`. Then open `notebooks/03_model_comparison.ipynb`.

## Phase 4
```powershell
python -m pytest
python scripts/run_mastery.py        # BKT alone, and gradient boosting with BKT features (about 10-20 minutes)
python scripts/run_clustering.py     # learner segments (a few seconds)
```
`run_mastery.py` appends two rows to `results/results_table.csv` and writes `results/oof_mastery.csv` and `results/bkt_params.csv`. `run_clustering.py` writes `results/students_clusters.csv`, `cluster_profiles.csv`, `cluster_model_selection.csv` and `cluster_summary.json`. Then open `notebooks/04_mastery_and_clustering.ipynb`.

## Phase 5
```powershell
python -m pytest
python scripts/run_recommender.py    # recommenders (about 1-3 minutes on the real data)
python scripts/run_simulation.py     # simulated classroom + teaching policies (about 1-2 minutes; needs results/bkt_params.csv)
```
`run_recommender.py` compares a popularity baseline, a content-based model, user-kNN collaborative filtering and biased ALS matrix factorisation on a per-student 20% problem holdout. `run_simulation.py` builds simulated students from the BKT parameters of Phase 4, trains two Q-learning teachers, and compares them with heuristic policies and an oracle in four scenarios (base, forgetting, noisy answers, slow learners), with bootstrap intervals and paired gains. Results are appended to `results/results_table.csv` and saved as `recommender_results.csv`, `policy_results.csv`, `policy_training_curve.csv`. Then open `notebooks/05_recommender_and_policy.ipynb`.

## Phase 6
```powershell
python -m pip install streamlit python-docx
python -m pytest
python scripts/run_simulation.py     # re-run: adds forgetting-aware tutor variants
python scripts/run_ablation.py       # feature-group ablation (about as slow as run_mastery.py)
python scripts/run_final.py          # FINAL holdout evaluation: run ONCE, after all decisions are made
python scripts/make_report.py        # writes reports/final_report.md and .docx from results/
streamlit run app/streamlit_app.py   # interactive demo
```
`run_final.py` refuses to run twice (use `--force` only to reproduce the same run), because re-running it while tuning would turn the holdout into a development set. Then open `notebooks/06_final_evaluation.ipynb`.
