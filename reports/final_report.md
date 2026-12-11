# Adaptive Tutor: knowledge tracing, recommendation and teaching policies

*AIML end-semester project, GIKI. Generated from results/ by scripts/make_report.py*

## 1. Problem and data

An adaptive tutor should estimate what a student knows, predict what they will get right, recommend what to practise next, and choose a teaching strategy. This project builds each part and evaluates it honestly on the ASSISTments 2009-2010 skill-builder log.

- 3002 students, 277540 interactions, 112 skills, 17705 problems after cleaning (from 525534 raw rows).
- Overall accuracy 0.659.
- Splits are by student: five cross-validation folds plus a holdout of unseen students that was used once, for the final evaluation. Features use only earlier interactions.

## 2. Predicting the next answer

Models are compared with student-level 5-fold cross-validation (AUC, log-loss, Brier score, expected calibration error, and AUC on the last 20% of each history).

**Cross-validation results (development students)**

| phase | model | auc_mean | auc_std | logloss_mean | ece_mean | auc_tail_mean |
|---|---|---|---|---|---|---|
| phase4_mastery | HistGB + BKT mastery features | 0.7859 | 0.0055 | 0.5144 | 0.0076 | 0.7937 |
| phase3_models | Gradient boosting (HistGB) | 0.7825 | 0.0062 | 0.5174 | 0.0087 | 0.7898 |
| phase3_models | Random forest | 0.7802 | 0.0055 | 0.5202 | 0.0125 | 0.7898 |
| phase3_models | MLP (small ANN) | 0.7782 | 0.0049 | 0.5216 | 0.0109 | 0.7862 |
| phase3_models | Bagged trees | 0.7767 | 0.0062 | 0.5226 | 0.0074 | 0.7848 |
| phase3_models | Logistic regression | 0.7692 | 0.0051 | 0.5314 | 0.009 | 0.7806 |
| phase3_models | Linear SVM (calibrated) | 0.769 | 0.0051 | 0.5317 | 0.0103 | 0.7802 |
| phase3_models | AdaBoost | 0.7677 | 0.0054 | 0.5622 | 0.0904 | 0.7787 |
| phase3_models | Decision tree | 0.7638 | 0.0063 | 0.5349 | 0.01 | 0.7743 |
| phase2_baselines | PFA (logistic) | 0.716 | 0.0032 | 0.5709 | 0.0106 | 0.7327 |
| phase4_mastery | BKT (per-skill) | 0.7126 | 0.0033 | 0.5725 | 0.0103 | 0.7283 |
| phase2_baselines | Per-problem mean | 0.6897 | 0.0082 | 0.5899 | 0.0099 | 0.699 |
| phase2_baselines | Per-student mean (past only) | 0.6721 | 0.005 | 0.596 | 0.012 | 0.6763 |
| phase2_baselines | Per-skill mean | 0.6232 | 0.0074 | 0.6198 | 0.0094 | 0.6415 |
| phase2_baselines | Majority class | 0.5 | 0.0 | 0.6425 | 0.0055 | 0.5 |

### 2.1 Final evaluation on unseen students

**Holdout students, 95% student-level bootstrap interval for AUC**

| model | auc_mean | auc_lo | auc_hi | logloss_mean | brier_mean | ece_mean | auc_tail_mean |
|---|---|---|---|---|---|---|---|
| Per-skill mean | 0.6079 | 0.5963 | 0.6188 | 0.6215 | 0.2158 | 0.0128 | 0.6194 |
| Per-problem mean | 0.681 | 0.6719 | 0.6914 | 0.5915 | 0.2029 | 0.0057 | 0.6762 |
| PFA (logistic) | 0.7216 | 0.707 | 0.7377 | 0.5642 | 0.1906 | 0.011 | 0.7332 |
| BKT (per-skill) | 0.7167 | 0.7009 | 0.7317 | 0.5663 | 0.1911 | 0.0077 | 0.726 |
| Logistic regression | 0.7795 | 0.767 | 0.7924 | 0.5183 | 0.1718 | 0.0098 | 0.7824 |
| Random forest | 0.7912 | 0.7793 | 0.8038 | 0.5067 | 0.1677 | 0.0157 | 0.7931 |
| Gradient boosting (HistGB) | 0.7931 | 0.7815 | 0.8056 | 0.5032 | 0.1665 | 0.0068 | 0.7949 |
| HistGB + BKT mastery features | 0.7951 | 0.7832 | 0.8074 | 0.5012 | 0.1658 | 0.0066 | 0.7954 |

**Paired AUC differences (a minus b) with 95% intervals**

| model_a | model_b | auc_diff | lo | hi | significant |
|---|---|---|---|---|---|
| HistGB + BKT mastery features | Gradient boosting (HistGB) | 0.002 | 0.001 | 0.003 | True |
| HistGB + BKT mastery features | PFA (logistic) | 0.0735 | 0.0647 | 0.0815 | True |
| HistGB + BKT mastery features | BKT (per-skill) | 0.0784 | 0.07 | 0.0861 | True |
| Gradient boosting (HistGB) | PFA (logistic) | 0.0715 | 0.0625 | 0.0795 | True |
| BKT (per-skill) | PFA (logistic) | -0.0049 | -0.0084 | -0.0016 | True |

5 of 5 compared pairs differ with an interval that excludes zero. Pairs whose interval includes zero should be reported as 'no evidence of a difference'.

The highest holdout AUC is HistGB + BKT mastery features at 0.7951 (95% interval 0.7832 to 0.8074).

![Final holdout AUC with intervals](D:\Courses\3rd_Semester\AiMl\adaptive-tutor\results\figures\final_auc.png)

### 2.2 Ablation

**Gradient boosting on feature subsets (5-fold CV)**

| model | auc_mean | auc_std | logloss_mean | auc_tail_mean | notes |
|---|---|---|---|---|---|
| HistGB: All features | 0.7859 | 0.0055 | 0.5144 | 0.7937 | 21 features; AUC vs all +0.0000 (fold sd 0.0000) |
| HistGB: - BKT mastery | 0.7825 | 0.0062 | 0.5174 | 0.7898 | 19 features; AUC vs all -0.0034 (fold sd 0.0007) |
| HistGB: - item difficulty | 0.7467 | 0.0034 | 0.5457 | 0.7612 | 18 features; AUC vs all -0.0392 (fold sd 0.0034) |
| HistGB: - user history | 0.7583 | 0.0043 | 0.5409 | 0.7681 | 5 features; AUC vs all -0.0277 (fold sd 0.0016) |
| HistGB: User history only | 0.7231 | 0.0027 | 0.5617 | 0.7385 | 16 features; AUC vs all -0.0628 (fold sd 0.0041) |
| HistGB: Item difficulty only | 0.6896 | 0.0084 | 0.589 | 0.6972 | 3 features; AUC vs all -0.0963 (fold sd 0.0034) |
| HistGB: BKT only | 0.7142 | 0.0028 | 0.5709 | 0.7318 | 2 features; AUC vs all -0.0717 (fold sd 0.0054) |

## 3. Learner segments

K-means with k = 3 on 6 PCA components; restart stability (ARI) 0.831. Agreement with hierarchical and Gaussian-mixture clustering is lower (ARI 0.49 and 0.26), so the segments are soft groupings along a spectrum rather than sharply separated groups.

**Segment profiles**

| cluster | students | share | log_n | accuracy | improvement | n_skills_log | mean_logt | std_logt | log_attempts | hint_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1102 | 0.432 | 3.108 | 0.73 | 0.042 | 1.445 | 10.137 | 0.871 | 0.847 | 0.087 |
| 1 | 796 | 0.312 | 5.014 | 0.704 | -0.028 | 3.074 | 9.846 | 1.324 | 0.879 | 0.118 |
| 2 | 654 | 0.256 | 3.513 | 0.361 | -0.058 | 1.654 | 9.654 | 1.09 | 1.156 | 0.427 |

## 4. Recommender

Each student's problems were split 80/20. Models predict success on the held-out 20% and rank them by predicted weakness (precision@10 of problems the student really got wrong).

**Recommender results (single split, no intervals)**

| model | auc_mean | rmse_mean | weak_precision_at_n | notes |
|---|---|---|---|---|
| Popularity (problem mean) | 0.6834 | 0.4524 | 0.4582 | base rate of wrong answers 0.344 |
| Content-based (skill profile + difficulty) | 0.7564 | 0.4261 | 0.4673 | base rate of wrong answers 0.344 |
| User-kNN collaborative | 0.7952 | 0.4171 | 0.4916 | base rate of wrong answers 0.344 |
| Latent factor (biased ALS) | 0.7998 | 0.4099 | 0.4771 | base rate of wrong answers 0.344 |

## 5. Teaching policies in simulation

Simulated students follow BKT dynamics with parameters learned from the real data, plus per-student speed differences and prerequisites. The tutor sees only answers. The oracle sees the hidden state and is an upper bound. Results are for the simulator, not for real students.

**Share of skills truly mastered after the session**

| model | simulator:base | simulator:forgetting | simulator:noisy | simulator:slow |
|---|---|---|---|---|
| Oracle (sees true state) | 0.887 | 0.533 | 0.881 | 0.85 |
| Q-learning (trained on all scenarios) | 0.84 | 0.438 | 0.812 | 0.812 |
| Heuristic: weakest | 0.839 | 0.438 | 0.814 | 0.81 |
| Q-learning (trained on base) | 0.839 | 0.438 | 0.813 | 0.81 |
| Heuristic: weakest (forgetting-aware belief) | 0.839 | 0.441 | 0.811 | 0.809 |
| Heuristic: curriculum | 0.832 | 0.435 | 0.81 | 0.809 |
| Heuristic: uncertain | 0.83 | 0.446 | 0.805 | 0.804 |
| Heuristic: spaced | 0.82 | 0.438 | 0.802 | 0.796 |
| Heuristic: random | 0.794 | 0.43 | 0.785 | 0.776 |
| Heuristic: spaced (forgetting-aware belief) | 0.793 | 0.435 | 0.784 | 0.775 |
| Heuristic: round_robin | 0.793 | 0.432 | 0.789 | 0.776 |

Q-learning (trained on base): paired gain over the best heuristic -0.000 (95% interval -0.001 to 0.001).

Q-learning (trained on all scenarios): paired gain over the best heuristic 0.000 (95% interval -0.001 to 0.002).

## 6. Limitations

- One dataset, one school year; results may not transfer to other systems or subjects.
- Skill labels and problem order come from the log; the skill-builder design (practise until 3 correct in a row) makes early attempts more informative than late ones.
- The simulator is built from the same BKT model the tutor uses, so it favours BKT-style tutors and says nothing about real learning gains. A classroom trial would be needed.
- Recommender results use a single random split.
- Clustering silhouette is low; segments are descriptive, not definitive.
- Hyper-parameters were set to sensible defaults, not tuned extensively.

## 7. Growth path

- Deep learning: replace BKT with deep knowledge tracing (LSTM / attention) and compare under the same protocol.
- NLP and vision: read problem text for difficulty and skill; handle handwritten or diagram answers.
- LLMs: generate hints and explanations, grounded in the tutor's belief state.
- Agentic AI: an agent that plans a multi-session study path using the knowledge-tracing and policy modules.

## References

- Corbett, A. T. and Anderson, J. R. (1995). Knowledge tracing: modeling the acquisition of procedural knowledge. User Modeling and User-Adapted Interaction, 4.
- Pavlik, P. I., Cen, H. and Koedinger, K. R. (2009). Performance Factors Analysis: a new alternative to knowledge tracing. AIED.
- Piech, C. et al. (2015). Deep knowledge tracing. NeurIPS.
- Koren, Y., Bell, R. and Volinsky, C. (2009). Matrix factorization techniques for recommender systems. IEEE Computer, 42(8).
- Feng, M., Heffernan, N. and Koedinger, K. (2009). Addressing the assessment challenge with an online system that tutors as it assesses. User Modeling and User-Adapted Interaction, 19.
- Check these entries against the format your instructor requires before submission.
