# Execution Plan — TextLift

Build in a dedicated virtual environment:
```
python -m venv .venv-textlift && source .venv-textlift/bin/activate
pip install pandas numpy scikit-learn matplotlib scipy
pip install xgboost==3.4.1 lightgbm==4.7.0    # or xgboost==2.1.4 on Python <3.12
pip install shap==0.52.0                       # or older pin on Python <3.12
pip install sentence-transformers==6.0.1       # needs Python 3.10+
pip install bertopic==0.17.4
pip install imbalanced-learn==0.14.2
pip install optuna==4.8.0
```

## Week 1 — baseline, done carefully
- **Day 1:** EDA. Check the class balance on `Recommended IND` (expect it heavily
  skewed) — this decides the eval metric now, not later.
  **Checkpoint:** several hundred rows have empty Review Text — decide upfront to
  exclude them from the text-vs-no-text comparison, or you're comparing apples to
  oranges.
- **Days 2-3:** Build the structured-only baseline — **deliberately excluding
  `Rating`**. Rating is sentiment already quantized into a number; including it turns
  "does text add signal" into a tautology. Use Age, Positive Feedback Count,
  Division/Department/Class Name, Clothing ID (frequency-encoded) instead. Decide
  explicitly whether Positive Feedback Count is even fair game — it accumulates *after*
  the review is posted — and state whichever framing you pick in the README.
  **Checkpoint:** if baseline AUC is suspiciously high (>0.85), something leaked back in.
- **Days 4-5:** Handle class imbalance — SMOTE (compared against simple
  class-weighting) **inside the CV fold only**, plus Platt calibration
  (`CalibratedClassifierCV`), since SMOTE-trained trees are usually overconfident.
- **Days 6-7:** Buffer; write up baseline results so far.

## Week 2 — the NLP layer
- **Days 8-9:** Generate Sentence-BERT embeddings for Review Text, plus a lighter
  TF-IDF+SVD arm (~100-200 components) as a second comparison point.
- **Days 10-11:** Run BERTopic (LDA mentioned as the classical comparison checked, not
  deep-built). Budget real time to manually read and label the top 10-15 topics —
  shipping raw "Topic 7" labels reads as unfinished.
- **Day 12:** Train the augmented model (baseline features + embeddings + topic flags).
  Run the likelihood-ratio test on a logistic-regression pair (baseline logit vs.
  augmented logit with PCA'd embedding components) as the primary statistical claim;
  report the headline XGBoost AUC lift as the practical result it corroborates.
- **Day 13:** SHAP on the augmented model; attribute negative-outcome predictions to
  specific topics (e.g. sizing/fit complaints) and quantify their share.
- **Days 14-15:** Writeup, repo polish, ROC/PR curves (baseline vs. augmented, side by
  side) as hero chart.
- **Days 16-17:** Buffer.

## Mistake traps
1. Fitting SMOTE before the train/test split — leaks synthetic neighbors of test-set
   minority rows into training. SMOTE goes inside the CV loop, always.
2. Including Rating (or other post-hoc signals like Positive Feedback Count) in the
   "structured baseline" without deciding on a framing — makes the core research
   question circular.
3. Reporting accuracy on an imbalanced target — lead with PR-AUC or
   recall-on-minority; accuracy rewards always guessing the majority class.
4. Shipping BERTopic's default output unchecked — read the representative docs per
   topic and merge/drop incoherent ones before calling them "engineered features."
5. Treating an in-sample likelihood-ratio p-value as the whole story when the augmented
   model has far more parameters — corroborate with held-out performance, not just the
   LR statistic.

## Resume bullets
- Built baseline (structured features, XGBoost/LightGBM) vs. augmented (Sentence-BERT
  embeddings + BERTopic topics) models predicting purchase-recommendation outcomes on
  23K+ e-commerce reviews
- Deliberately excluded star rating from baseline features to avoid a circular research
  question, isolating the true incremental value of review text over weak structured
  signals
- Confirmed text features added statistically significant lift via a likelihood-ratio
  test (p<0.01), improving held-out AUC from [X] to [Y]
- Handled severe class imbalance with SMOTE (fold-internal only) and Platt
  calibration; SHAP attribution traced [X]% of negative-outcome signal to the top 3
  BERTopic topics

## Interview prep
1. *"Why exclude star rating from your baseline?"* — Rating is quantized sentiment;
   including it collapses the question you're trying to answer. Frame it as a
   deliberate design choice, and mention it was run as a separate ablation rather than
   ignored entirely.
2. *"How did you validate the topics were meaningful, not noise?"* — Describe reading
   representative docs per topic and merging/dropping incoherent ones.
3. *"Walk me through the likelihood-ratio test — what would make you distrust the
   result?"* — Explain nested models and the chi-squared statistic, then flag the
   honest caveat: with a high-dimensional embedding, "extra parameters" needs a
   sensible definition, which is exactly why it ran on the reduced logistic pair
   rather than raw XGBoost.

## Done checklist
- [ ] Runs top-to-bottom in a fresh clone/environment, no manual patching
- [ ] README has a 1-line summary, the ROC/PR chart embedded as an image, a results
      table, and a how-to-reproduce section
- [ ] The likelihood-ratio test is actually run, with its p-value reported
- [ ] No leakage: SMOTE and any resampling fit only inside training folds
- [ ] `requirements.txt` verified by deleting the venv and reinstalling from it once
