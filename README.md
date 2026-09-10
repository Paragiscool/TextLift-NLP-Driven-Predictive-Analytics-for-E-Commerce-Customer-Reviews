# TextLift — NLP-Driven Predictive Analytics for E-Commerce Customer Reviews

## The 30-second version
A supervised-learning project testing whether unstructured review text adds real
predictive value beyond cheap structured signals (age, category, feedback count) when
predicting purchase recommendation — and proving the answer with a significance test,
not just a bigger AUC number.

**Status: planned, not yet built.** See `execution_plan.md` and `research_and_analysis.md`
for the reasoning behind every tool choice below.

## What this proves
- NLP fundamentals beyond calling an API: embeddings, topic modeling, and knowing what
  each one actually buys you
- A properly justified baseline (excluding tautological features on purpose)
- Statistical rigor: a likelihood-ratio test backing the "text adds value" claim

## Approach (planned)
```
Women's Clothing E-Commerce Reviews (23,486 rows)
    -> structured-only baseline (Age, Positive Feedback Count, Division/Dept/Class -- NOT Rating)
    -> class imbalance handling (SMOTE, fold-internal only) + Platt calibration
    -> Sentence-BERT embeddings + TF-IDF/SVD comparison arm
    -> BERTopic topics (LDA as classical baseline mentioned, not deep-built)
    -> augmented model (baseline + embeddings + topics)
    -> significance test: logistic-regression LR test (nested models) as the primary claim
    -> SHAP on the augmented model for negative-outcome drivers
```

## Tech stack — and why
| Tool | Role | Why this over the obvious alternative |
|---|---|---|
| Sentence-BERT | Text embeddings | Lets the project claim "transformer embeddings beat classical baseline too," not just "text beats no text" |
| BERTopic | Topic extraction | More coherent topics than LDA in practice; LDA still run once as the classical comparison point |
| Logistic regression (for the LR test) | Significance testing | XGBoost doesn't give a well-defined likelihood; the LR test needs one, so it runs on a reduced logistic pair, corroborating — not replacing — the headline XGBoost result |
| SMOTE (fold-internal) + Platt calibration | Class imbalance | SMOTE-trained trees are usually overconfident; calibration corrects that |

## Repo structure
```
textlift-review-signal/
├── README.md
├── research_and_analysis.md
├── execution_plan.md
├── requirements.txt
├── data/{raw,processed}/
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb
│   ├── 02_embeddings_and_topics.ipynb
│   ├── 03_augmented_model_and_significance.ipynb
│   └── 04_shap_explainability.ipynb
├── src/
│   ├── data_loader.py
│   ├── baseline_model.py
│   ├── text_features.py
│   └── significance_tests.py
└── reports/figures/
```

## Design decisions worth knowing about
- Star Rating deliberately excluded from the baseline — it's sentiment already
  quantized into a number, so including it would make "does text add signal" a
  tautology
- Positive Feedback Count is also flagged as a judgment call — it accumulates *after*
  the review is posted, so it only belongs in the feature set under a "retrospective
  analysis" framing, not a "predict at submission time" framing; whichever framing is
  chosen gets stated explicitly in the README
- The significance claim runs on a reduced logistic-regression pair, not raw XGBoost —
  a classical likelihood-ratio test needs a well-defined likelihood that XGBoost
  doesn't cleanly provide

## What I'd change at larger scale
- A held-out temporal split instead of a random split, if predicting forward in time
  in production
- A proper topic-coherence metric (e.g. `c_v`) instead of manual read-through, once
  topic count grows beyond what's manually reviewable

## Portfolio narrative
Paired with Persuadables, this project closes the causal/statistical-rigor gap against
existing agentic-AI work (Zetheta's compliance agent, the Portfolio Rebalancer): those
show the ability to *build* sophisticated systems, these two show the ability to
*falsify* results before shipping them.

## Status
Planned, not yet executed. Results/metrics will be filled in here once built — see
`execution_plan.md`'s done checklist for the bar this needs to clear first.
