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
