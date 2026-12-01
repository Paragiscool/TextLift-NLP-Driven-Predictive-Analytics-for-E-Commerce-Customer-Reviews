# TextLift — Visual Study & Senior ML Interview Guide

**Back to:** [Executive README](README.md) | [Research & Analysis](research_and_analysis.md) | [Execution Plan](execution_plan.md)

This guide turns the entire TextLift pipeline into a first-principles study reference: how each modeling trap is avoided, the math behind the statistical proof, *"How to Read This Chart"* study cards for all 10 saved figures, and 10 senior ML interview Q&As backed by verified project numbers.

---

## 1. Big-Picture Mental Model (Why TextLift Exists)

Most customer-review NLP portfolios fall into two traps: they predict purchase recommendation using **Star Rating** (which makes the problem trivial because a 4–5 star rating *already is* a recommendation), or they report a higher test AUC without checking for **data leakage** or proving **statistical significance**.

TextLift asks a harder, falsifiable question:

> *On `22,641` written e-commerce reviews (`81.89%` Recommended vs. `18.11%` Not Recommended), does unstructured review text add **statistically significant** and practically useful predictive signal beyond cheap structured metadata (`Age`, `Positive Feedback Count`, `Division/Department/Class`) — and can we prove **which themes** drive negative outcomes?*

| Dimension | Naive ML Portfolio Project | TextLift Statistical Rigor |
|---|---|---|
| **Baseline Fairness** | Leaves `Rating` in features → fake `0.95+` baseline AUC | Excludes `Rating` ($\rho = 0.696$ tautology); audits `Positive Feedback Count` via CV ablation (`-0.0035` PR-AUC diff) |
| **Missing-Text Handling** | Drops or fills `"missing"` silently | Drops `845` empty-text rows (`3.60%`) so arms share identical rows, and documents selection bias (`91.60%` vs. `81.89%` rec rate) |
| **Class Imbalance** | Applies SMOTE before splitting or optimizes accuracy (`81.9%` dummy floor) | Applies SMOTE strictly **inside CV folds**, wraps with Platt calibration (`Brier: 0.1967 → 0.1479`), leads with **minority PR-AUC (`0`)** |
| **NLP Signal Claim** | Compares only "text vs. no text" | Benchmarks `BERTopic Only` (`0.2215`) vs. `TF-IDF/SVD(50)` (`0.6778`) vs. `SBERT + BERTopic` (`0.6898` PR-AUC, `0.9150` ROC-AUC) |
| **Significance Proof** | Points at a bigger AUC number | Runs nested MLE logistic regressions with **Pivoted-QR + PCA(20)** (`LR = 6,356.23`, `p < 1e-300`, $\Delta\text{BIC} = -6,160.14$) |
| **Explainability** | Prints 384 uninterpretable embedding indices | Uses exact `TreeExplainer` additivity (`90.0%` text share) + BERTopic themes to pinpoint fabric quality & boxy fit |

---

## 2. Zero-Leakage Training & Calibration Flowchart

Resampling an imbalanced dataset (`81.89%` class 1 vs. `18.11%` class 0) before splitting creates **data leakage**: synthetic minority samples generated via SMOTE's $k$-nearest neighbors bleed information from held-out validation/test rows into training. Furthermore, training XGBoost on a 50/50 SMOTE-balanced fold shifts predicted probabilities away from the true `18.11%` prior — inflating Brier score from `0.1479` to `0.1967`. Wrapping the entire `imblearn.pipeline.Pipeline` inside `CalibratedClassifierCV(method="sigmoid")` fits Platt scaling on **un-resampled calibration folds**, restoring true probabilities without sacrificing ranking power (`ROC-AUC: 0.5417 → 0.5428`).

```mermaid
flowchart LR
    subgraph WRONG ["MISTAKE TRAP: Leaky Pipeline (DO NOT DO)"]
        W1["Full Dataset"] --> W2["Apply SMOTE on All Data"]
        W2 --> W3["Train/Test Split"]
        W3 --> W4["Synthetic Clones Leak into Test -> Fake High AUC"]
    end

    subgraph RIGHT ["TEXTLIFT PIPELINE: Strictly Leakage-Free"]
        R1["Stratified 80/20 Split First"] --> R2["Train Fold Only (Inside CV)"]
        R2 --> R3["Fit StandardScaler + OHE"]
        R3 --> R4["Apply SMOTE Only on Train Fold"]
        R4 --> R5["Train XGBoost"]
        R5 --> R6["Fit Platt Sigmoid Calibrator on Un-Resampled Val Fold"]
        R6 --> R7["Evaluate Once on Untouched Test Set (Brier: 0.1967 -> 0.1479)"]
    end
```

---

## 3. How the Formal Likelihood-Ratio (LR) Test Works

Tree ensembles like XGBoost do not define a smooth parametric likelihood function or a clean degrees-of-freedom count ($df$), so you cannot compute a classical Likelihood-Ratio test directly on XGBoost. Instead, TextLift proves significance on a **nested MLE logistic regression pair** (`statsmodels.Logit`, `n = 18,112` training rows):

1. **Pivoted-QR Rank Filter on Structured Features:** Product taxonomy (`Division → Department → Class`) is hierarchical, so naive one-hot encoding creates exact linear dependencies even with `drop="first"`. Pivoted QR on the mean-centered matrix drops collinear columns, yielding a full-rank `X_struct` of `22` independent predictors so Newton-Raphson MLE converges cleanly.
2. **PCA(20) on SBERT Embeddings:** Fit strictly on `train_sbert` (`384`-dim), `PCA(20)` produces `20` orthogonal text predictors capturing `45.24%` of embedding variance, giving a crisp $\Delta df = 20$ parameter budget.
3. **Nested Hypothesis Equations:**

$$LR = 2\left(\ell_{\text{full}} - \ell_{\text{null}}\right) \sim \chi^2_{\Delta df}$$

$$\text{Pseudo-}R^2_{\text{McFadden}} = 1 - \frac{\ell_{\text{model}}}{\ell_{\text{intercept}}}, \qquad \text{BIC} = -2\ell + k \ln(n)$$

For the primary test (`Structured` vs. `+ SBERT-PCA(20)`):
$$LR = 2\big(-5{,}305.38 - (-8{,}483.50)\big) = 6{,}356.23 \quad (\Delta df = 20,\; p < 10^{-300},\; \Delta\text{BIC} = -6{,}160.14)$$

```mermaid
flowchart TD
    S1["Structured Features (Age, PosFB, Div/Dept/Class)"] --> S2["OneHot(drop=first, min_freq=25) + Pivoted-QR Rank Filter"]
    S2 --> S3["Full-Rank X_struct: 22 Independent Columns"]
    T1["SBERT Embeddings (384-dim)"] --> T2["PCA(20) Fit on Train Only (45.24% Variance)"]
    T2 --> T3["Orthogonal X_sbert_pcs: 20 Columns"]

    S3 --> M0["Null Model M0: MLE Logit(y ~ 1 + X_struct) | LL = -8,483.50 | Pseudo-R2 = 0.0100"]
    S3 --> M1["Full Model M1: MLE Logit(y ~ 1 + X_struct + X_sbert_pcs) | LL = -5,305.38 | Pseudo-R2 = 0.3809"]
    T3 --> M1

    M0 --> LR["LR = 2 * (LL_full - LL_null) = 6,356.23"]
    M1 --> LR
    LR --> P["Chi-Square Test (df = 20) -> p < 1e-300 | Delta BIC = -6,160.14 -> REJECT H0"]
```

---

## 4. How TreeSHAP Turns 384 Black-Box Dimensions into Business Insights

Individual SBERT dimensions (`sbert_0`–`sbert_383`) are semantically entangled — inspecting `sbert_142` alone tells stakeholders nothing. Because **TreeSHAP values are exact and additive in log-odds space**:

$$\sum_{j=1}^{431} \phi_j(x) = f(x) - \mathbb{E}[f(X)]$$

summing the 384 SBERT SHAP values row-by-row gives the **exact** log-odds contribution of dense review semantics without approximation error. Grouping test reviews by their BERTopic cluster then bridges dense SBERT prediction accuracy (`89.5%` attribution) with human-readable product complaints (`0.5%` direct topic attribution, `69.5%` of negative text impact concentrated in the top 3 themes).

```mermaid
flowchart LR
    A["XGBoost Augmented Model (431 Features)"] --> B["Exact TreeExplainer on Test Set (4,529 Rows)"]
    B --> C1["384 SBERT Dim SHAP Values"]
    B --> C2["15 BERTopic Dummy SHAP Values"]
    B --> C3["32 Structured Feature SHAP Values"]

    C1 --> D1["Sum Additively -> SBERT Text Signal (89.5% Share)"]
    C2 --> D2["Sum Additively -> BERTopic Signal (0.5% Share)"]
    C3 --> D3["Keep Granular -> PosFB 8.5%, Age 1.4%, Taxonomy 0.1%"]

    D1 --> E["Group Test Reviews by BERTopic Theme"]
    D2 --> E
    E --> F["Top 3 Negative Drivers (69.5% of Negative Text SHAP): Thin/Cheap Fabric & Boxy Fit"]
```

---

## 5. Complete Annotated Visual Gallery (All 10 Charts)

### Phase 1 — Exploratory Data Analysis & Exclusion Audits

#### 1. Target Imbalance & Star Rating Tautology Proof
![Target Distribution and Rating Tautology](reports/figures/01_eda_target_and_rating_tautology.png)

- **What this chart shows:** The class imbalance of `recommended_ind` across all `22,641` clean reviews (left) alongside the exact recommendation rate for each 1–5 star `rating` bucket (right).
- **Key quantitative takeaway:** `81.89%` (`18,540`) of reviews are positive vs. `18.11%` (`4,101`) negative, while `rating` splits recommendations almost deterministically (`1.83%` rec at 1-star, `6.07%` at 2-star, `41.45%` at 3-star, `96.66%` at 4-star, `99.82%` at 5-star).
- **20-second interview talking point:** *"This single figure justifies two core design choices: why a dummy majority classifier hits `81.9%` accuracy (forcing us to track minority PR-AUC), and why excluding `Rating` prevents a circular tautology."*

#### 2. Structured Feature Distributions by Outcome
![Structured Feature Distributions](reports/figures/01_eda_structured_features.png)

- **What this chart shows:** How `age`, `log1p(positive_feedback_count)`, and `department_name` vary across `Recommended (1)` vs. `Not Recommended (0)`.
- **Key quantitative takeaway:** Customer age and log feedback counts show heavy distribution overlap across classes (`45.6%` of reviews have zero feedback; median = `1`, max = `122`), and department non-recommendation rates span only a narrow band (`15.0%` Bottoms to `25.4%` Trend).
- **20-second interview talking point:** *"Even before fitting XGBoost, the raw distributions preview why metadata alone hits a hard ceiling — happy and unhappy buyers look virtually indistinguishable by age or department."*

#### 3. Spearman Correlations & Review Word-Count Overlap
![Spearman Correlation Matrix and Review Word Count](reports/figures/01_eda_correlations_and_text_len.png)

- **What this chart shows:** Rank correlations across numeric features and `recommended_ind` (left) plus kernel density curves of review word count by outcome (right).
- **Key quantitative takeaway:** `rating` correlates at Spearman $\rho = 0.696$ (`0.70` rounded) with the target, whereas all non-tautological signals are near zero (`age = 0.035`, `positive_feedback_count = -0.075`, `review_word_count = -0.029`); median word counts are nearly identical (`61` words for class `0` vs. `58` for class `1`).
- **20-second interview talking point:** *"Review length alone (`-0.029`) does not separate sentiment — predicting dissatisfaction requires understanding the **meaning** inside the words, not just counting them."*

---

### Phase 2 — Structured-Only Baseline & Platt Calibration

#### 4. Baseline ROC, Minority PR & Reliability Calibration Curves
![Baseline ROC, Minority PR and Calibration Curves](reports/figures/01_baseline_roc_pr_calibration.png)

- **What this chart shows:** Held-out test ROC curves, minority-class (`0`) Precision-Recall curves, and 10-bin calibration curves comparing `XGBoost + SMOTE + Platt`, `LightGBM + SMOTE + Platt`, and `XGBoost + SMOTE (Uncalibrated)`.
- **Key quantitative takeaway:** Structured baselines hover just above random (`ROC-AUC = 0.5428`, `Minority PR-AUC = 0.2084` vs. `0.1811` no-skill), while Platt scaling cuts Brier score from `0.1967` (orange uncalibrated curve shifted left by 50/50 SMOTE) down to `0.1479` right along the perfect-calibration diagonal.
- **20-second interview talking point:** *"Look at the right panel: uncalibrated SMOTE pushes predicted probabilities down toward `0.50` even though true positives occur `81.9%` of the time. Wrapping the SMOTE pipeline in `CalibratedClassifierCV` fixes calibration error by `24.8%` with zero ranking loss."*

---

### Phase 3 — Unsupervised NLP Features (Train-Only)

#### 5. BERTopic Themes Ranked by Non-Recommendation Rate
![BERTopic Non-Recommendation Rate by Topic](reports/figures/02_bertopic_not_rec_rate.png)

- **What this chart shows:** The `15` train-set BERTopic clusters (`min_cluster_size=120`, `nr_topics=15`) ranked by non-recommendation percentage against the `18.1%` training baseline.
- **Key quantitative takeaway:** Non-recommendation risk varies more than `4×` across semantic themes — from `25.1%` (`Outlier / Mixed`, `n = 3,358`) and `19.4%` (`T0: dress, size, skirt, love`, `n = 6,018`) down to `5.8%` (`T7: soft, super soft, super, great`, `n = 257`).
- **20-second interview talking point:** *"Fit-heavy garment categories like dresses and mixed complaint outliers carry 3×–4× the failure rate of reviews praising fabric softness — proving BERTopic extracts business-relevant structure without label supervision."*

#### 6. 2D UMAP Projection of SBERT Embeddings
![SBERT 2D UMAP by Topic and Outcome](reports/figures/02_sbert_umap_topics.png)

- **What this chart shows:** A `5,000`-review stratified training sample of 384-dim SBERT vectors projected to 2D via UMAP, colored by BERTopic cluster (left) and ground-truth `recommended_ind` (right).
- **Key quantitative takeaway:** SBERT embeddings form distinct semantic neighborhoods by garment/topic (`18.5%` train outliers in gray), while negative (`0`, orange) reviews scatter across multiple product clusters rather than sitting in one isolated blob.
- **20-second interview talking point:** *"Because dissatisfaction shows up inside every garment cluster (dresses, pants, sweaters), a coarse 15-topic label alone misses fine-grained sentiment — which explains why `BERTopic Only` only hits `0.2215` PR-AUC while full SBERT hits `0.6898`."*

---

### Phase 4 — Augmented 4-Arm Ablation & Nested LR Proof

#### 7. Hero Result: Baseline vs. Text-Augmented ROC & Minority PR Curves
![Hero ROC and Minority PR Comparison](reports/figures/03_hero_baseline_vs_augmented_roc_pr.png)

- **What this chart shows:** Side-by-side held-out test (`n = 4,529`) ROC and Minority-Class PR curves across all 4 modeling arms, annotated with the primary nested LR test (`LR = 6,356.2`, `df = 20`, `p < 1e-300`).
- **Key quantitative takeaway:** Minority PR-AUC jumps `3.31×` (`0.2084 → 0.6898`) and ROC-AUC jumps `+0.3722` (`0.5428 → 0.9150`); the full SBERT + BERTopic model also beats the classical `TF-IDF/SVD(50)` arm (`0.6898` vs. `0.6778` PR-AUC; `0.9150` vs. `0.9047` ROC-AUC).
- **20-second interview talking point:** *"This hero chart proves two claims simultaneously: unstructured review text carries overwhelming predictive signal (`3.31×` PR-AUC lift, `p < 1e-300`), and transformer embeddings capture compositional nuance missed by classical bag-of-words."*

---

### Phase 5 — Exact TreeSHAP Explainability

#### 8. Global Feature-Group Attribution & Interpretable Beeswarm
![SHAP Feature-Group Attribution and Beeswarm](reports/figures/04_shap_summary_and_groups.png)

- **What this chart shows:** Additive mean `|SHAP|` log-odds impact grouped across text vs. structured signals (left) and the beeswarm distribution of the top 12 non-embedding features (right).
- **Key quantitative takeaway:** Review text contributes `90.0%` of total model impact (`2.4817` / `89.5%` SBERT + `0.0129` / `0.5%` BERTopic) vs. `10.0%` combined for `Positive Feedback Count` (`0.2360` / `8.5%`), `Customer Age` (`0.0393` / `1.4%`), and `Product Taxonomy` (`0.0035` / `0.1%`). Notice high `Positive Feedback Count` (pink dots) pushes log-odds negative — unhappy reviews attract more community helpfulness votes.
- **20-second interview talking point:** *"SHAP validates our entire thesis inside the tree model itself: 90% of predictive power comes from the text, and even the strongest structured variable (`Positive Feedback Count`) works mostly as a post-hoc proxy for complaint visibility."*

#### 9. Negative-Outcome Text Attribution by BERTopic Theme
![SHAP Negative Topic Attribution](reports/figures/04_shap_negative_topic_attribution.png)

- **What this chart shows:** Each BERTopic theme's share of total negative-outcome text `|SHAP|` (`Volume × Intensity`, left) and mean text SHAP log-odds push on true negative reviews (right).
- **Key quantitative takeaway:** Just three themes — `T0: dress, size, skirt, love` (`35.8%`, `282` neg), `Outlier / Mixed` (`23.5%`, `197` neg), and `T1: love, cute, great, size` (`10.2%`, `87` neg) — drive `69.5%` of all negative-outcome text attribution; meanwhile `T4` (`-1.14`) and `T3` (`-1.08`) show the strongest per-review negative intensity.
- **20-second interview talking point:** *"Volume × SHAP intensity separates frequent business leaks (dress sizing/fit at `35.8%` of total negative impact) from high-severity niche issues (`T4` sweaters at `-1.14` average log-odds push)."*

#### 10. Individual Negative-Case SHAP Waterfall Explanations
![SHAP Waterfall Negative Cases](reports/figures/04_shap_waterfall_negative_cases.png)

- **What this chart shows:** Grouped feature-level SHAP waterfalls for two held-out `Not Recommended (0)` test reviews (`Case 1`: row `3645` in `T0`; `Case 2`: row `1060` in `Outlier / Mixed`).
- **Key quantitative takeaway:** Starting from base log-odds `0.017`, SBERT text embeddings drive `Case 1` down by `-4.86` log-odds (calibrated `P(Rec) = 0.084`, overriding `+0.37` from zero feedback) and drive `Case 2` down by `-4.41` log-odds (calibrated `P(Rec) = 0.083`).
- **20-second interview talking point:** *"For individual auditability, summing the 384 embedding SHAP values lets product managers read a clean 5-bar waterfall explaining why a `"thin material / poor quality"` dress review got flagged with `>91%` non-recommendation certainty."*

---

## 6. Metric & Math Cheat Sheet (Quick Revision Table)

| Concept / Metric | Formula / Definition | TextLift Verified Numbers | Why It Matters Here |
|---|---|---|---|
| **Minority PR-AUC (`0`)** | Area under Precision-Recall curve for `y = 0` (`Not Recommended`) | Baseline `0.2084` → Augmented `0.6898` (no-skill = `0.1811`) | Primary metric; focuses directly on catching the `18.11%` unhappy buyers without majority-class inflation |
| **Majority PR-AUC (`1`)** | Area under Precision-Recall curve for `y = 1` | Baseline `0.8396` → Augmented `0.9787` | Deceptively high floor (`0.8189`) even for a weak baseline |
| **Accuracy Trap** | $\frac{TP + TN}{N}$ | Baseline OOF-tuned `34.56%` vs. Dummy all-1s `81.89%` vs. Augmented `87.15%` | Tuning for minority F1 on a weak `0.54` ROC-AUC model lowers accuracy below a dummy predictor — proving why accuracy must never lead |
| **ROC-AUC** | $P(\hat{p}_{\text{pos}} > \hat{p}_{\text{neg}})$ | Baseline `0.5428` → TF-IDF/SVD `0.9047` → Augmented `0.9150` | Threshold-free ranking power across both classes |
| **Brier Score** | $\frac{1}{n}\sum (y_i - \hat{p}_i)^2$ | Baseline uncal `0.1967` → Baseline Platt `0.1479` → Augmented `0.0879` | Measures probability calibration accuracy; proves Platt scaling fixes SMOTE distortion |
| **OOF Threshold Tuning** | Threshold maximizing $F_1^{(0)}$ on **training OOF** probabilities only | Baseline `t = 0.8452` (`F1 = 0.3079`) / Augmented `t = 0.6436` (`F1 = 0.6523`) | Prevents test-set threshold leakage while turning calibrated probabilities into actionable decisions |
| **Train-Only NLP Fit** | `.fit_transform(train)` and `.transform(test)` | `TF-IDF/SVD(50)`, `BERTopic` (`HDBSCAN(prediction_data=True)`), `PCA(20)` | Prevents test-set vocabulary, IDF weights, UMAP manifolds, and topic boundaries from leaking into training |

---

## 7. 10 Tough Senior ML Interview Questions & Model Answers

1. **Why did you exclude `Rating` from the baseline?**
   > Star `Rating` is already customer sentiment quantized into an integer: our EDA showed a Spearman correlation of `0.696` with `recommended_ind`, where 4–5 star reviews are `96.7%–99.8%` recommended and 1–2 star reviews are `93.9%–98.2%` not recommended. Leaving `Rating` in the baseline turns "does review text add predictive value?" into a circular tautology. By excluding it, we isolate what free-text actually contributes beyond non-sentiment metadata.

2. **Why did you keep `Positive Feedback Count`, and doesn't that risk post-submission leakage?**
   > Helpfulness votes accumulate *after* a review goes live, so `Positive Feedback Count` is only valid under a **retrospective analysis** framing (auditing historical reviews) and invalid for real-time submission-time moderation. Rather than hiding this judgment call, `src/data_loader.py` exposes an explicit `include_positive_feedback` flag and documents the retrospective framing in `README.md`. Crucially, our 5-fold CV ablation showed excluding it shifts baseline minority PR-AUC by only `-0.0035` (`0.2193 → 0.2158`), proving our headline lift does not depend on it.

3. **Why did dropping 845 missing-text rows create selection bias, and how did you handle it?**
   > Dropping empty `Review Text` rows is necessary so the structured-only baseline and text-augmented model are evaluated on the exact same `22,641`-row sample; otherwise, any lift could be confounded by differing sample compositions. However, our audit revealed those `845` empty-text reviews recommend at `91.60%` (`8.40%` negative) compared to `81.89%` (`18.11%` negative) when text is present — dissatisfied shoppers are ~2.2× more likely to write text. Rather than pretending the sample is unbiased, we explicitly scope all claims *conditional on a customer writing a review*.

4. **Why did your calibrated baseline get `0.0000` minority recall at `t = 0.50`, and isn't that a bug?**
   > It's the expected behavior of a well-calibrated weak model on imbalanced data. Structured features carry minimal signal (`ROC-AUC = 0.5428`), so Platt calibration pulls predicted probabilities `P(Recommended=1)` back toward the true `81.89%` base rate (`Brier = 0.1479`), leaving virtually no predictions below `0.50`. That is exactly why we evaluate ranking with threshold-free minority PR-AUC (`0.2084`) and tune discrete decision cutoffs strictly on training out-of-fold predictions (`t = 0.8452` → `0.8037` recall, `0.3079` F1).

5. **Why wrap SMOTE in `CalibratedClassifierCV` instead of just using `scale_pos_weight`?**
   > Both SMOTE and `scale_pos_weight` improve minority-class gradient visibility during tree splitting, but both also distort predicted log-odds away from the true `18.11%` prior (`Brier = 0.1967` for uncalibrated SMOTE). Wrapping an `imblearn.pipeline.Pipeline` inside `CalibratedClassifierCV(method="sigmoid")` ensures SMOTE executes *strictly inside each calibration training fold*, while Platt scaling fits on the *un-resampled* held-out fold. That recovers well-calibrated probabilities (`Brier = 0.1479` baseline, `0.0879` augmented) with zero leakage.

6. **Why did BERTopic alone (`PR-AUC = 0.2215`) barely beat the baseline while SBERT (`0.6898`) crushed it?**
   > As our 2D UMAP projection shows, dissatisfaction cuts across every garment category: a 1-star dress complaint and a 5-star dress rave often sit in the same `T0: dress, size, skirt, love` topic cluster (`19.4%` non-recommendation rate). Coarse 15-topic IDs capture *what product is discussed* (useful for business grouping), whereas 384-dim `all-MiniLM-L6-v2` embeddings preserve fine-grained *evaluative sentiment and nuance*, lifting minority PR-AUC to `0.6898` and ROC-AUC to `0.9150`.

7. **Why run the Likelihood-Ratio test on Logistic Regression instead of XGBoost?**
   > A classical Likelihood-Ratio test requires nested parametric models with exact maximum log-likelihoods and well-defined parameter counts ($\Delta df$) so $2(\ell_{\text{full}} - \ell_{\text{null}})$ follows an asymptotic $\chi^2_{\Delta df}$ distribution. Boosted decision trees optimize non-parametric split ensembles where effective degrees of freedom are ill-defined. Running the LR suite on nested MLE `statsmodels.Logit` (`LR = 6,356.23`, `df = 20`, `p < 1e-300`) provides the formal statistical proof, while held-out XGBoost PR-AUC (`0.2084 → 0.6898`) demonstrates the practical lift.

8. **Why did you need Pivoted-QR decomposition and `PCA(20)` before running `statsmodels.Logit`?**
   > Unregularized MLE logistic regression uses Newton-Raphson Hessian inversion, which fails or diverges under exact multicollinearity or quasi-complete separation. Because `Division → Department → Class` is nested, `OneHotEncoder(drop="first")` still leaves exact linear dependencies, which Pivoted QR automatically prunes to `22` full-rank structured columns. Reducing 384 normalized SBERT dimensions via train-fit `PCA(20)` creates `20` strictly orthogonal text features (`45.24%` variance) and keeps the incremental parameter budget disciplined at $\Delta df = 20$.

9. **How do you prove SBERT actually beats classical bag-of-words (`TF-IDF+SVD`)?**
   > We test it both practically and statistically. On the untouched `4,529`-row test set under identical XGBoost + SMOTE + Platt pipelines, SBERT + BERTopic outperforms `TF-IDF/SVD(50)` on minority PR-AUC (`0.6898` vs. `0.6778`), ROC-AUC (`0.9150` vs. `0.9047`), and Brier score (`0.0879` vs. `0.0898`). Statistically, our third nested LR test adds `SBERT-PCA(20)` *on top of* `Structured + TF-IDF/SVD(20)` and still rejects the null (`LR = 1,936.77`, `df = 20`, `p < 1e-300`, Pseudo-$R^2$: `0.3812 → 0.4942`, $\Delta\text{BIC} = -1,740.68$).

10. **How did you make 384 opaque SBERT dimensions explainable to non-technical stakeholders?**
    > We leveraged exact additivity of `shap.TreeExplainer` in log-odds space: summing the 384 SBERT SHAP values per review gives the exact total semantic text push (`89.5%` global attribution share, plus `0.5%` from BERTopic = `90.0%` text total). We then aggregated test-set negative-outcome SHAP values across BERTopic themes, showing that `T0` (`35.8%`), `Outlier / Mixed` (`23.5%`), and `T1` (`10.2%`) drive `69.5%` of negative text impact — backed by readable 5-group waterfall plots (`P(Rec) ≈ 0.083–0.084`) pointing straight to thin/cheap fabric and boxy fit.
