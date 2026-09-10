# Research & Design Rationale — TextLift

Consolidated research behind the tool choices and design decisions in this project,
current as of September 2026.

## Dataset: Women's Clothing E-Commerce Reviews
- Kaggle (nicapotato/womens-ecommerce-clothing-reviews): 23,486 rows, 10 feature
  variables including Clothing ID, Age, Title, Review Text, Rating, Recommended IND
  (the binary target), Positive Feedback Count, Division/Department/Class Name
- Several hundred rows have empty Review Text — excluded from the text-vs-no-text
  comparison rather than imputed, to avoid comparing apples to oranges

## NLP stack
- `sentence-transformers` (6.0.1, needs Python 3.10+) — pulls in PyTorch + transformers;
  the first embedding-model download is real bandwidth, worth doing on Day 1 on a real
  connection so it's cached before it's needed
- `bertopic` (0.17.4) for topic extraction, with LDA run once as the classical
  comparison baseline
- `imbalanced-learn` (0.14.2) for SMOTE, used fold-internally only

## Why the significance test runs on logistic regression, not XGBoost
A classical likelihood-ratio test compares nested models' log-likelihoods, which
requires a well-defined likelihood function. XGBoost's boosted-tree structure doesn't
give one cleanly. The defensible path: run the LR test on a logistic-regression pair
(baseline logit vs. augmented logit with PCA-reduced embedding components), and treat
that as the primary statistical claim — with the headline XGBoost AUC lift reported as
the practical result the LR test corroborates, not the number the LR test was computed
on directly.

## Library versions (pinned as of this research)
| Library | Version |
|---|---|
| xgboost | 3.4.1 (or `<3` on Python <3.12) |
| lightgbm | 4.7.0 |
| shap | 0.52.0 (or `<0.50` on Python <3.12) |
| sentence-transformers | 6.0.1 |
| bertopic | 0.17.4 |
| imbalanced-learn | 0.14.2 |
| optuna | 4.8.0 |

## Sources
- https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- https://pypi.org/project/sentence-transformers/
- https://pypi.org/project/bertopic/
- https://pypi.org/project/imbalanced-learn/
- https://pypi.org/project/lightgbm/
