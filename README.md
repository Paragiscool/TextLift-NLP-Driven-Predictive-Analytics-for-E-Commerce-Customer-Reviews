# TextLift — NLP-Driven Predictive Analytics for E-Commerce Customer Reviews

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![XGBoost 3.4.1](https://img.shields.io/badge/XGBoost-3.4.1-189FDD)](requirements.txt)
[![Sentence-BERT](https://img.shields.io/badge/Sentence--BERT-all--MiniLM--L6--v2-FF9D00)](src/text_features.py)
[![BERTopic 0.17.4](https://img.shields.io/badge/BERTopic-0.17.4-6B4FBB)](src/text_features.py)
[![SHAP 0.52.0](https://img.shields.io/badge/SHAP-0.52.0-E63946)](notebooks/04_shap_explainability.ipynb)
[![LR Test](https://img.shields.io/badge/Nested%20LR%20Test-p%20%3C%201e--300-1B9E77)](src/significance_tests.py)

**Documentation Navigation:** [Study & Interview Guide](STUDY_GUIDE.md) | [Research & Analysis](research_and_analysis.md) | [Execution Plan](execution_plan.md)

![Hero Comparison: Baseline vs. Text-Augmented Models](reports/figures/03_hero_baseline_vs_augmented_roc_pr.png)

---

## Executive Verdict (30-Second Summary)

A supervised-learning and statistical-rigor study testing whether unstructured customer review text adds real, statistically significant predictive signal beyond cheap structured metadata (`Age`, `Positive Feedback Count`, `Division/Department/Class Name`) when predicting purchase recommendation (`Recommended IND`) on the **Women's Clothing E-Commerce Reviews** dataset (`23,486` raw / `22,641` clean non-empty-text rows; `81.89%` Recommended vs. `18.11%` Not Recommended).

| Headline Metric | Structured Baseline | Full Text-Augmented | Verified Lift / Proof |
|---|---:|---:|---|
| **Minority-Class PR-AUC (`0 = Not Recommended`)** | `0.2084` | **`0.6898`** | **`+0.4814` (`3.31×` lift; no-skill = `0.1811`)** |
| **ROC-AUC (Held-Out Test, `n = 4,529`)** | `0.5428` | **`0.9150`** | **`+0.3722` discrimination lift** |
| **Brier Score (Calibration Error, lower = better)** | `0.1479` | **`0.0879`** | **`-0.0600` (`40.6%` error reduction)** |
| **Nested MLE Logistic LR Test (`n = 18,112`, `df = 20`)** | `LL = -8,483.50` | `LL = -5,305.38` | **`LR = 6,356.23`, `p < 1e-300`, Pseudo-$R^2$: `0.0100 → 0.3809`** |
| **Beyond Classical Bag-of-Words (`TF-IDF/SVD` → `+ SBERT`)** | `0.6778` PR-AUC | **`0.6898` PR-AUC** | **`LR = 1,936.77`, `p < 1e-300` (Pseudo-$R^2$: `0.3812 → 0.4942`)** |
| **Exact `TreeExplainer` SHAP Attribution** | `10.0%` structured | **`90.0%` review text** | **`89.5%` SBERT + `0.5%` BERTopic (`69.5%` neg impact in top 3 themes)** |

---

## Problem Statement (Plain English)

### The Real-World Scenario
An online women's clothing retailer collects thousands of customer reviews (`23,486` raw reviews; `22,641` with written text). About **4 in 5 buyers (`81.89%`)** recommend the item, while **~1 in 5 (`18.11%`)** do *not* recommend it (`Recommended IND = 0`). Catching those unhappy `18.11%` customers early helps merchandising teams fix bad fabrics, sizing flaws, and high-return SKUs.

### The Core Research Question
*Does reading the messy, unstructured text a customer writes actually add real, mathematically provable predictive power beyond cheap database columns (Age, Product Category, Positive Feedback Count) — and does modern deep-learning NLP (Sentence-BERT) beat classical word-counting NLP (TF-IDF)?*

### What Goes In vs. What Comes Out

| Role | Features / Columns | Plain-English Note |
|---|---|---|
| **Structured Inputs (Cheap Metadata)** | `Age`, `Positive Feedback Count`, `Division`, `Department`, `Class` | Basic tabular data already sitting in a store's database |
| **Unstructured Text Input** | `Title` + `Review Text` (`full_text`) | Free-form English written by the buyer |
| **Deliberately Excluded Input** | `Rating` (1–5 stars) | Excluded on purpose — star rating is already the answer in disguise (4–5 stars = `96.7%–99.8%` recommended; Spearman $\rho = 0.696$) |
| **Target Output (What We Predict)** | `Recommended IND` (`0` = Not Recommended, `1` = Recommended) | Focus is on catching the rare `0` (unhappy) class |

### Why a Naive ML Solution Fails
1. *The Accuracy Trap:* Guessing "Recommended" for everyone gets `81.89%` accuracy while catching **0%** of unhappy buyers.
2. *The Cheating-Feature Trap:* Including 1–5 star `Rating` makes the model look smart without proving text adds any value.
3. *The Data-Leakage Trap:* Applying SMOTE (oversampling) or TF-IDF/BERTopic before splitting train/test leaks answers into the exam and fakes high scores.

---

## End-to-End System Architecture

```mermaid
flowchart TD
    A["Raw Kaggle CSV: 23,486 Reviews"] --> B["Data Cleaning & Exclusions (src/data_loader.py)"]
    B --> B1["Drop 845 Empty-Text Rows (Selection Bias Audited)"]
    B --> B2["Exclude Star Rating (Spearman rho = 0.696 Tautology)"]
    B1 --> C["Clean Dataset: 22,641 Reviews (81.89% Pos / 18.11% Neg)"]
    B2 --> C
    C --> D["Stratified 80/20 Split (random_state = 42)"]
    D --> E["Train Split: 18,112 Rows"]
    D --> F["Held-Out Test Split: 4,529 Rows (Untouched)"]

    E --> G1["Structured Baseline (Age, PosFB, Div/Dept/Class)"]
    E --> G2["NLP Feature Fit - Train Only (src/text_features.py)"]
    G2 --> H1["Sentence-BERT all-MiniLM-L6-v2 (384-dim GPU)"]
    G2 --> H2["TF-IDF + TruncatedSVD (50-dim Classical Arm)"]
    G2 --> H3["BERTopic: UMAP + HDBSCAN (15 Themes)"]

    G1 --> I["Leakage-Free Model Pipeline: Preprocessor -> Fold-Internal SMOTE -> XGBoost -> Platt Calibration"]
    H1 --> I
    H2 --> I
    H3 --> I

    F --> J["Single Held-Out Evaluation (OOF-Tuned Thresholds)"]
    I --> J

    E --> K["Formal Proof: Pivoted-QR MLE Logit Nested LR Suite (src/significance_tests.py)"]
    H1 --> K
    H2 --> K

    J --> L["Result: Minority PR-AUC 0.2084 -> 0.6898 (3.31x) | ROC-AUC 0.5428 -> 0.9150"]
    K --> M["Proof: LR = 6,356.23, df = 20, p < 1e-300 | Pseudo-R2 0.0100 -> 0.3809"]
    I --> N["TreeSHAP Attribution (90.0% Text Share -> Top Negative Fit/Quality Themes)"]
```

### Follow One Real Customer Review End-to-End (`row_idx = 3645`)

- **Raw Review Text:** *"Disappointed purchase. Material is too thin and quality is poor"*
- **Step 1 (Clean & Split):** Has non-empty text → kept and placed in the untouched held-out test set (`y_true = 0`, Not Recommended).
- **Step 2 (Structured Baseline Guess):** Looking only at Age, Product Category, and Feedback Count, the baseline has almost no clue whether this buyer hated the dress (overall baseline ROC-AUC is `0.5428`, barely above a `0.500` coin flip).
- **Step 3 (NLP Understanding):** Sentence-BERT converts the review into a 384-number meaning vector, and BERTopic tags it under theme `T0: dress, size, skirt, love`.
- **Step 4 (Augmented Prediction):** The calibrated XGBoost model drops its predicted recommendation probability to **`P(Recommended) = 0.0838`** (91.6% confident the buyer did *not* recommend it).
- **Step 5 (SHAP Explanation):** TreeSHAP shows the review text pushed the prediction down by **`-4.85` log-odds**, flagging thin/poor material quality as the exact reason for the negative outcome.

---

## Held-Out 4-Arm Ablation (`n = 4,529`)

All modeling arms use **XGBoost + strictly fold-internal SMOTE + Platt scaling (`CalibratedClassifierCV`)** on the identical stratified 80/20 split (`random_state=42`; `820` minority class `0` / `3,709` majority class `1`). Operating thresholds for discrete minority recall/F1 are tuned strictly on training out-of-fold (OOF) predictions (`0.8452` for baseline, `0.6436` for full augmented) to prevent test leakage.

| Model Arm | Minority PR-AUC (0) | ROC-AUC | Minority Recall (0) | Minority Precision (0) | Minority F1 (0) | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Structured Baseline** (`XGB + SMOTE + Platt`, OOF $t=0.85$) | `0.2084` | `0.5428` | `0.8037` | `0.1904` | `0.3079` | `0.1479` |
| **2. Structured + BERTopic Only** ($t=0.50$) | `0.2215` | `0.5696` | `0.0000` | `0.0000` | `0.0000` | `0.1471` |
| **3. Structured + TF-IDF/SVD(50)** [Classical Arm, $t=0.50$] | `0.6778` | `0.9047` | `0.5988` | `0.6708` | `0.6327` | `0.0898` |
| **4. Augmented: Struct + SBERT + BERTopic** ($t=0.50$) | **`0.6898`** | **`0.9150`** | `0.5756` | **`0.6982`** | `0.6310` | **`0.0879`** |
| **4b. Full Augmented (OOF-tuned $t=0.6436$)** | **`0.6898`** | **`0.9150`** | **`0.6659`** | `0.6393` | **`0.6523`** | **`0.0879`** |

- **5-Fold Stratified CV (Train, Full Augmented):** Minority PR-AUC = `0.7383 ± 0.0165`, ROC-AUC = `0.9242 ± 0.0068`, Brier Score = `0.0812 ± 0.0030`.
- **5-Fold Stratified CV (Train, Structured Baselines):** `XGBoost + SMOTE + Platt` hits `0.2193 ± 0.0061` PR-AUC (`0.5679 ± 0.0122` ROC-AUC, `0.1471 ± 0.0004` Brier), beating `LightGBM + SMOTE + Platt` (`0.2140 ± 0.0082` PR-AUC, `0.5605 ± 0.0116` ROC-AUC, `0.1474 ± 0.0003` Brier).

> **In plain English:** A random coin-flip guesser gets `0.181` Minority PR-AUC, and cheap database columns barely nudge it to `0.2084` — whereas reading the review text jumps performance `3.31×` to `0.6898` while cutting probability error (Brier score) nearly in half from `0.1479` to `0.0879`. Notice also why BERTopic alone (`0.2215`) barely helped: knowing *what item* someone wrote about ("dress") doesn't tell you whether they *loved* or *hated* it.

---

## Formal Statistical Significance (Nested Likelihood-Ratio Tests)

Because gradient-boosted trees do not define a clean parametric log-likelihood or parameter count ($df$), statistical significance is tested via nested unregularized MLE logistic regressions (`statsmodels.Logit`) on `train_df` (`n = 18,112`). A **pivoted-QR rank filter** removes hierarchical dummy collinearity (`Division → Department → Class`), leaving `22` linearly independent structured columns, while `PCA(20)` produces orthogonal SBERT components (`45.24%` embedding variance).

| Nested Hypothesis Test | $n$ | $\Delta df$ | $\text{LL}_{\text{null}}$ | $\text{LL}_{\text{full}}$ | LR Statistic | $p$-value | Pseudo-$R^2$ ($\text{null} \to \text{full}$) | $\Delta\text{AIC}$ | $\Delta\text{BIC}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Structured vs. + SBERT-PCA(20)** | `18,112` | `20` | `-8,483.50` | `-5,305.38` | **`6,356.23`** | `< 1e-300` | `0.0100 → 0.3809` | `-6,316.23` | **`-6,160.14`** |
| **Structured vs. + TF-IDF/SVD(20)** | `18,112` | `20` | `-8,483.50` | `-5,302.79` | **`6,361.41`** | `< 1e-300` | `0.0100 → 0.3812` | `-6,321.41` | **`-6,165.32`** |
| **Structured + TF-IDF/SVD(20) vs. + SBERT-PCA(20)** | `18,112` | `20` | `-5,302.79` | `-4,334.41` | **`1,936.77`** | `< 1e-300` | `0.3812 → 0.4942` | `-1,896.77` | **`-1,740.68`** |

> **In plain English:** Instead of just saying "the AUC looks bigger," we ran a courtroom-style statistical proof (`LR = 6,356.23`, `p < 1e-300`), meaning the odds that review text only helped by random luck are practically zero. Even after giving the model classical word counts (`TF-IDF/SVD`), modern Sentence-BERT still adds huge statistically significant predictive power (`LR = 1,936.77`, `p < 1e-300`).

---

## SHAP Explainability & Negative-Outcome Drivers

```mermaid
pie showData
    title Global Model Log-Odds Attribution (Mean |SHAP| Share on Test Set)
    "SBERT Embeddings (384 dims)" : 89.5
    "Positive Feedback Count" : 8.5
    "Customer Age" : 1.4
    "BERTopic Themes (15 topics)" : 0.5
    "Product Taxonomy (Div/Dept/Class)" : 0.1
```

Using exact `TreeExplainer` (`shap==0.52.0`) on the `4,529` held-out test reviews (`431` features, base log-odds = `0.0170`), **review text drives `90.0%` of total model attribution** (`89.5%` SBERT embeddings + `0.5%` BERTopic themes) compared to `10.0%` across all structured features (`8.5%` Positive Feedback Count, `1.4%` Age, `0.1%` Product Taxonomy).

On true non-recommended reviews (`n = 820`), the top 3 BERTopic clusters account for **`69.5%`** of all negative-outcome text attribution:
1. **`T0: dress, size, skirt, love`** — `35.8%` share (`282/1,550` not recommended, `18.2%`)
2. **`Outlier / Mixed`** — `23.5%` share (`197/767` not recommended, `25.7%`)
3. **`T1: love, cute, great, size`** — `10.2%` share (`87/582` not recommended, `14.9%`)

Qualitative inspection of the strongest negative-SHAP reviews (`P(Rec) ≈ 0.083–0.089`) points directly to **thin/cheap fabric quality** and **boxy or unflattering fit**.

> **In plain English:** If the model's final decision were worth `$1.00`, **`$0.90`** (`89.5%` SBERT + `0.5%` BERTopic) comes from the customer's written words and only **`$0.10`** comes from all structured database columns combined.

<details>
<summary>Click to view SHAP Feature-Group & Topic Diagnostics</summary>

![SHAP Feature-Group Attribution and Top Structured/Topic Drivers](reports/figures/04_shap_summary_and_groups.png)

![SHAP Negative-Outcome Topic Attribution](reports/figures/04_shap_negative_topic_attribution.png)

</details>

---

## 5 Key Methodological Decisions

1. **Star `Rating` deliberately excluded:** EDA confirms `Rating` correlates at Spearman $\rho = 0.696$ with `recommended_ind` (1-star: `1.83%` rec, 2-star: `6.07%` rec, 4-star: `96.66%` rec, 5-star: `99.82%` rec). Including `Rating` would make "does review text add signal?" a tautology.
2. **Explicit retrospective framing + ablation (`Positive Feedback Count`):** Helpfulness votes accumulate *after* a review is posted, so TextLift adopts an explicit **retrospective analysis framing** (`include_positive_feedback=True`). A 5-fold CV ablation proves dropping it shifts baseline minority PR-AUC by only `-0.0035` (`0.2193 → 0.2158`).
3. **Empty-text rows dropped with selection-bias audit:** `845` rows (`3.60%`) missing `Review Text` are excluded so structured-only and text-augmented arms share the identical `22,641`-row sample. Empty-text rows recommend at `91.60%` (`8.40%` negative) vs. `81.89%` (`18.11%` negative) for written reviews — dissatisfied buyers are ~2.2× more likely to leave text, so claims are scoped conditional on a review having text.
4. **Fold-internal SMOTE + Platt calibration:** SMOTE is placed strictly inside `imblearn.pipeline.Pipeline` per CV fold and wrapped in `CalibratedClassifierCV(method="sigmoid")`. On the held-out test baseline, Platt scaling cuts Brier score from `0.1967` (uncalibrated SMOTE) down to `0.1479` with zero loss in ranking (`0.5417 → 0.5428` ROC-AUC).
5. **Strict train-only unsupervised NLP fitting:** `TF-IDF + TruncatedSVD(50)`, `BERTopic` (`UMAP + HDBSCAN(prediction_data=True)`), and `PCA(20)` are fit strictly on `train_df` (`18,112` rows) and projected onto `test_df` (`4,529` rows) via `.transform()`.

---

## New to This Repo? Start Here (Guided Reading Map)

| File / Folder | What It Does (Plain English) | Best For |
|---|---|---|
| [`README.md`](README.md) | High-level problem statement, architecture, and final proof | Everyone (start here, 5 min) |
| [`STUDY_GUIDE.md`](STUDY_GUIDE.md) | Annotated gallery of all 10 charts, math intuition, and 10 interview Q&As | Learners & interview prep (15 min) |
| [`notebooks/01_eda_and_baseline.ipynb`](notebooks/01_eda_and_baseline.ipynb) | Explores the dataset, proves why `Rating` is excluded, trains structured baseline | Seeing the problem & baseline setup |
| [`notebooks/02_embeddings_and_topics.ipynb`](notebooks/02_embeddings_and_topics.ipynb) | Turns reviews into SBERT vectors, TF-IDF features, and 15 BERTopic themes | Learning NLP feature engineering |
| [`notebooks/03_augmented_model_and_significance.ipynb`](notebooks/03_augmented_model_and_significance.ipynb) | Compares all 4 models side-by-side and runs the formal LR statistical proof | Verifying the headline results |
| [`notebooks/04_shap_explainability.ipynb`](notebooks/04_shap_explainability.ipynb) | Opens the "black box" to show which words/themes drive unhappy reviews | Learning model explainability |
| `src/*.py` | Clean, reusable Python modules imported by all 4 notebooks | Inspecting production-style code |

---

## Repository Structure

```text
textlift-review-signal/
├── README.md                                  # Executive visual summary & verified results
├── STUDY_GUIDE.md                             # Visual study guide, 10 annotated charts & interview Q&As
├── research_and_analysis.md                   # Tool-choice rationale & pinned versions
├── execution_plan.md                          # Two-week build blueprint & done checklist
├── requirements.txt                           # Pinned dependencies (tested on Python 3.12)
├── data/
│   ├── raw/                                   # Place Kaggle CSV here (gitignored)
│   └── processed/                             # Clean Parquet, SBERT/SVD .npy, BERTopic .parquet (gitignored)
├── src/
│   ├── data_loader.py                         # CSV loading, cleaning, deliberate exclusions, stratified split
│   ├── baseline_model.py                      # Structured XGBoost/LightGBM + fold-internal SMOTE + Platt CV
│   ├── text_features.py                       # GPU-aware SBERT encoding, train-only TF-IDF+SVD & BERTopic
│   └── significance_tests.py                  # Pivoted-QR full-rank MLE Logit nested Likelihood-Ratio test suite
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb              # EDA audits, selection-bias check, baseline CV & calibration
│   ├── 02_embeddings_and_topics.ipynb         # SBERT (T4 GPU), TF-IDF+SVD, BERTopic vs. LDA, UMAP plots
│   ├── 03_augmented_model_and_significance.ipynb # 4-arm ablation, nested LR suite, hero ROC/PR chart
│   └── 04_shap_explainability.ipynb           # Exact TreeSHAP attribution, negative topic drivers & waterfalls
└── reports/figures/                           # 10 publication-ready PNG figures
```

---

<details>
<summary><strong>Beginner's Glossary: Every ML & Stats Term Used in This Repo (Click to Expand)</strong></summary>

| Term | Plain-English Meaning |
|---|---|
| **Class Imbalance (`81.89%` vs. `18.11%`)** | One outcome happens ~4.5× more often than the other, so standard models easily ignore the rarer unhappy reviews. |
| **PR-AUC (Minority Class `0`) vs. Accuracy** | PR-AUC measures how reliably the model catches rare `0` (Not Recommended) reviews without false alarms, whereas accuracy rewards guessing the `81.89%` majority blindly. |
| **ROC-AUC** | Measures how well the model ranks a random positive review higher than a random negative review (`0.500` = coin flip, `1.000` = perfect). |
| **SMOTE (Fold-Internal)** | Creates synthetic examples of rare unhappy reviews strictly inside each training fold so validation/test rows stay unseen. |
| **Platt Calibration & Brier Score** | Platt scaling adjusts distorted probabilities back to true real-world odds, and Brier score measures how close those predicted probabilities are to reality (lower is better). |
| **OOF (Out-of-Fold) Threshold Tuning** | Picks the classification cutoff using only cross-validation predictions on training rows so test-set answers never guide threshold choice. |
| **TF-IDF + TruncatedSVD** | A classical word-counting method that scores distinctive words/phrases and compresses them into `50` compact numerical columns. |
| **Sentence-BERT (SBERT) Embeddings** | A pretrained transformer that converts an entire review into a `384`-number vector capturing tone and sentence meaning rather than isolated keywords. |
| **BERTopic vs. LDA** | BERTopic groups reviews by semantic embedding similarity into cleaner themes than classical word-co-occurrence topic modeling (LDA). |
| **Nested LR Test, McFadden's Pseudo-$R^2$, & TreeSHAP** | A Likelihood-Ratio test proves added features genuinely improve a statistical model, Pseudo-$R^2$ tracks how much uncertainty they explain, and TreeSHAP splits each prediction fairly across features. |

</details>

---

## Reproduction Instructions

1. **Clone & create a virtual environment (Windows PowerShell or macOS/Linux):**
   ```bash
   git clone https://github.com/Paragiscool/TextLift-NLP-Driven-Predictive-Analytics-for-E-Commerce-Customer-Reviews.git
   cd TextLift-NLP-Driven-Predictive-Analytics-for-E-Commerce-Customer-Reviews
   ```
   ```powershell
   # Windows PowerShell:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux:
   python -m venv .venv
   source .venv/bin/activate
   ```
   Then install pinned dependencies:
   ```bash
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
   2. `notebooks/02_embeddings_and_topics.ipynb` (Colab T4 GPU recommended: `46.3s` SBERT + `168.5s` BERTopic)
   3. `notebooks/03_augmented_model_and_significance.ipynb` (CPU or GPU, ~2–4 min)
   4. `notebooks/04_shap_explainability.ipynb` (CPU or GPU, ~1 min)

   > **Compute Tip:** Notebooks `01`, `03`, and `04` run in 1–2 minutes on any laptop CPU, while Notebook `02` (SBERT + BERTopic) runs in ~4 minutes on a free **Google Colab T4 GPU** (and all 4 notebooks auto-detect Colab vs. local paths).

---

> **Want to master every statistical proof, anti-leakage pattern, and chart in this repo?**
> Explore the **[TextLift Visual Study & Interview Guide (`STUDY_GUIDE.md`)](STUDY_GUIDE.md)** — includes concept flowcharts, all 10 charts with *"How to Read This Chart"* takeaways, a metric/math cheat sheet, and 10 senior ML interview Q&As.
