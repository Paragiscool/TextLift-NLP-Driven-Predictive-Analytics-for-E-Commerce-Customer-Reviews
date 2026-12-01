# TextLift — NLP-Driven Predictive Analytics for E-Commerce Customer Reviews

![Hero Comparison: Baseline vs. Text-Augmented Models](reports/figures/03_hero_baseline_vs_augmented_roc_pr.png)

## The 30-second version
A supervised-learning and statistical-rigor study testing whether unstructured customer review text adds real, statistically significant predictive value beyond cheap structured signals (`Age`, `Positive Feedback Count`, product taxonomy) when predicting binary purchase recommendation (`Recommended IND`) on the Women's Clothing E-Commerce Reviews dataset (23,486 raw / 22,641 non-empty-text rows).

**Headline result (held-out test set, n = 4,529):**
- Adding **Sentence-BERT (`all-MiniLM-L6-v2`) + BERTopic** to the structured baseline raises **minority-class (`Not Recommended`) PR-AUC from `0.2084` → `0.6898` (`+0.4814`, `3.31×`)** and **ROC-AUC from `0.5428` → `0.9150` (`+0.3722`)**, while cutting Brier score from `0.1479` → `0.0879`.
- **Formal statistical proof (nested MLE Logistic Regression LR test, n = 18,112):** Adding 20 PCA-reduced SBERT components yields **`LR = 6,356.23` (`df = 20`, `p < 1e-300`)**, raising McFadden's Pseudo-$R^2$ from `0.0100` → `0.3809` ($\Delta\text{BIC} = -6{,}160.1$).
- **Beyond classical bag-of-words:** Adding SBERT-PCA(20) *on top of* TF-IDF/SVD(20) still yields **`LR = 1,936.77` (`p < 1e-300`, Pseudo-$R^2$: `0.3812` → `0.4942`)**, and outperforms the classical TF-IDF/SVD(50) XGBoost arm on held-out PR-AUC (`0.6898` vs. `0.6778`) and ROC-AUC (`0.9150` vs. `0.9047`).
- **SHAP explainability:** Exact `TreeExplainer` attribution shows **90.0%** of total model log-odds impact comes from review text (`89.5%` SBERT embeddings + `0.5%` BERTopic), with the top 3 themes driving **69.5%** of negative-outcome text attribution (thin/cheap fabric and boxy/unflattering fit).

---

## Held-Out Test Set Results

All modeling arms use **XGBoost + strictly fold-internal SMOTE + Platt scaling (`CalibratedClassifierCV`)** on the identical stratified 80/20 split (`random_state=42`). Operating thresholds for minority-class (`0 = Not Recommended`) recall/F1 are tuned strictly on training out-of-fold (OOF) predictions to prevent test leakage.

| Model Arm | Minority PR-AUC (0) | ROC-AUC | Minority Recall (0) | Minority Precision (0) | Minority F1 (0) | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Structured Baseline** (`XGB + SMOTE + Platt`, OOF $t=0.85$) | 0.2084 | 0.5428 | 0.8037 | 0.1904 | 0.3079 | 0.1479 |
| **2. Structured + BERTopic Only** ($t=0.50$) | 0.2215 | 0.5696 | 0.0000 | 0.0000 | 0.0000 | 0.1471 |
| **3. Structured + TF-IDF/SVD(50)** [Classical Arm, $t=0.50$] | 0.6778 | 0.9047 | 0.5988 | 0.6708 | 0.6327 | 0.0898 |
| **4. Augmented: Struct + SBERT + BERTopic** ($t=0.50$) | **0.6898** | **0.9150** | 0.5756 | **0.6982** | 0.6310 | **0.0879** |
| **4b. Augmented (OOF-tuned $t=0.64$)** | **0.6898** | **0.9150** | **0.6659** | 0.6393 | **0.6523** | **0.0879** |

*5-Fold Stratified CV on Full Augmented Model:* Minority PR-AUC = `0.7383 ± 0.0165`, ROC-AUC = `0.9242 ± 0.0068`, Brier = `0.0812 ± 0.0030`.

---

## Formal Statistical Significance (Nested Likelihood-Ratio Tests)

Because boosted trees do not define a clean parametric likelihood, statistical significance is verified via nested unregularized MLE logistic regressions (`statsmodels.Logit`) with a pivoted-QR full-rank structured design matrix (22 linearly independent features) and orthogonalized PCA/SVD text blocks:

| Nested Comparison | $n$ | $\Delta df$ | $\text{LL}_{\text{null}}$ | $\text{LL}_{\text{full}}$ | LR Statistic | $p$-value | Pseudo-$R^2$ ($\text{null} \to \text{full}$) | $\Delta\text{BIC}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Structured vs. + SBERT-PCA(20) | 18,112 | 20 | -8,483.50 | -5,305.38 | **6,356.23** | `< 1e-300` | `0.0100 → 0.3809` | -6,160.14 |
| Structured vs. + TF-IDF/SVD(20) | 18,112 | 20 | -8,483.50 | -5,302.79 | **6,361.41** | `< 1e-300` | `0.0100 → 0.3812` | -6,165.32 |
| Structured + TF-IDF/SVD(20) vs. + SBERT-PCA(20) | 18,112 | 20 | -5,302.79 | -4,334.41 | **1,936.77** | `< 1e-300` | `0.3812 → 0.4942` | -1,740.68 |

---

## Key Methodological & Design Decisions

1. **Star `Rating` deliberately excluded:** EDA confirms `Rating` has a Spearman correlation of `0.696` with `Recommended IND` (4–5 stars are 96.7%–99.8% recommended; 1–2 stars are 93.9%–98.2% not recommended). Including it would turn "does text add signal?" into a tautology.
2. **Explicit retrospective framing for `Positive Feedback Count`:** Because helpfulness votes accumulate *after* a review is posted, this project explicitly adopts a **retrospective analysis framing** (`include_positive_feedback=True`). A 5-fold CV ablation confirms excluding it shifts baseline minority PR-AUC by only `-0.0035` (`0.2193 → 0.2158`), so the framing choice does not inflate conclusions.
3. **Empty-text rows dropped with selection-bias audit:** 845 rows missing `Review Text` are excluded so baseline and text-augmented models share the exact same 22,641-row sample. Audit shows empty-text reviews have a `91.6%` recommendation rate vs. `81.9%` for written reviews — all claims are scoped *conditional on a customer submitting review text*.
4. **Zero-leakage imbalance handling & calibration:** SMOTE is placed strictly inside `imblearn.pipeline.Pipeline` per CV fold and wrapped in `CalibratedClassifierCV(method="sigmoid")`. On the baseline, Platt scaling reduces Brier score from `0.1967` (uncalibrated SMOTE) → `0.1479` without degrading ROC-AUC or PR-AUC.
5. **Train-only unsupervised NLP fitting:** TF-IDF+SVD, BERTopic (`UMAP + HDBSCAN(prediction_data=True)`), and PCA are fit strictly on `train_df` and projected onto `test_df` via `.transform()`.

---

## Explainability Findings (SHAP + BERTopic)

| Feature Group | Mean \|SHAP\| (Log-Odds) | Share of Attribution |
|---|---:|---:|
| SBERT Embeddings (384 dims, summed additively) | 2.4817 | **89.5%** |
| Positive Feedback Count | 0.2360 | 8.5% |
| Customer Age | 0.0393 | 1.4% |
| BERTopic Themes (15 topics) | 0.0129 | 0.5% |
| Product Taxonomy (Division / Dept / Class) | 0.0035 | 0.1% |

- **Top negative-outcome themes (held-out test set):** `T0: dress, size, skirt, love` (`35.8%` of negative text SHAP, 282 negative reviews), `Outlier / Mixed` (`23.5%`, 25.7% non-recommendation rate), and `T1: love, cute, great, size` (`10.2%`) — overwhelmingly driven by **thin/cheap fabric quality** and **boxy or unflattering fit**.
- Additional figures saved in `reports/figures/`:
  - `01_eda_target_and_rating_tautology.png`, `01_eda_structured_features.png`, `01_eda_correlations_and_text_len.png`
  - `01_baseline_roc_pr_calibration.png`
  - `02_bertopic_not_rec_rate.png`, `02_sbert_umap_topics.png`
  - `03_hero_baseline_vs_augmented_roc_pr.png`
  - `04_shap_summary_and_groups.png`, `04_shap_negative_topic_attribution.png`, `04_shap_waterfall_negative_cases.png`

---

## Repo Structure

```text
textlift-review-signal/
├── README.md
├── research_and_analysis.md
├── execution_plan.md
├── requirements.txt
├── data/
│   ├── raw/                  # Place Kaggle CSV here (gitignored)
│   └── processed/            # Clean Parquet, SBERT/SVD .npy, BERTopic .parquet (gitignored)
├── src/
│   ├── data_loader.py        # CSV loading, cleaning, deliberate exclusions, stratified split
│   ├── baseline_model.py     # Structured XGBoost/LightGBM + fold-internal SMOTE + Platt CV
│   ├── text_features.py      # GPU-aware SBERT encoding, train-only TF-IDF+SVD & BERTopic
│   └── significance_tests.py # Full-rank MLE Logit nested Likelihood-Ratio test suite
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb
│   ├── 02_embeddings_and_topics.ipynb
│   ├── 03_augmented_model_and_significance.ipynb
│   └── 04_shap_explainability.ipynb
└── reports/figures/          # Publication-ready PNG charts
```

---

## Reproduction Instructions

1. **Clone & install pinned dependencies:**
   ```bash
   git clone https://github.com/Paragiscool/TextLift-NLP-Driven-Predictive-Analytics-for-E-Commerce-Customer-Reviews.git
   cd TextLift-NLP-Driven-Predictive-Analytics-for-E-Commerce-Customer-Reviews
   pip install -r requirements.txt
   ```
2. **Download the dataset:**
   Download `Womens Clothing E-Commerce Reviews.csv` from [Kaggle (`nicapotato/womens-ecommerce-clothing-reviews`)](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) and place it in `data/raw/`.
3. **Run the pipeline sequentially:**
   ```bash
   python -m src.data_loader
   ```
   Then execute the four notebooks in order:
   1. `notebooks/01_eda_and_baseline.ipynb` (CPU, ~1 min)
   2. `notebooks/02_embeddings_and_topics.ipynb` (Colab T4 GPU recommended, ~4 min total)
   3. `notebooks/03_augmented_model_and_significance.ipynb` (CPU or GPU, ~2 min)
   4. `notebooks/04_shap_explainability.ipynb` (CPU or GPU, ~1 min)
