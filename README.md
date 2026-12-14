# When Does Model Choice Matter? A Small-Scale Replication of an Empirical Classifier Comparison

Final project for COGS 118A (Supervised Machine Learning Algorithms), UC San Diego, Fall 2026.

This project tests whether the main conclusions of Caruana and Niculescu-Mizil (2006) hold in a smaller, reproducible setting. Six classifiers are compared on five binary classification tasks, using three train/test splits (20/80, 50/50, 80/20) with three trials each and cross-validated tuning, for 270 tuned models in total.

## Files
| File | What it is |
|---|---|
| `report.pdf` | Full report: data, methods, results, figures and references |
| `01_data_prep.ipynb` | Data loading and preprocessing, hyperparameter grids, the experiment loop, and results tables |
| `requirements.txt` | Python packages needed to run the notebook |

## Setup
- **Classifiers:** boosted trees, random forest, SVM (linear and RBF), k-nearest neighbors, logistic regression, decision tree (scikit-learn)
- **Datasets:** Adult, Covertype, Letter, Spambase (UCI) and Telco Customer Churn (IBM)
- **Protocol:** 5-fold stratified cross-validated grid search on the training split only; results averaged over 3 trials

## Main findings
- Boosted trees ranked best (mean rank 1.6), followed by SVMs (2.5) and random forests (3.0), in line with the original study.
- SVMs were the most sensitive to tuning. Random forests matched SVM accuracy with about a third of the tuning time.
- Model choice mattered most on strongly non-linear problems (Letter, Covertype). On Adult and Telco, a tuned logistic regression was close to the best model.

## Run it
```
pip install -r requirements.txt
jupyter notebook 01_data_prep.ipynb
```
Datasets download automatically on first run. The full experiment takes about 45 minutes on a laptop.

## AI usage
I used Claude (Anthropic) during this project. See the AI Usage section of `report.pdf` for what it contributed.

## Reference
Caruana, R., and Niculescu-Mizil, A. (2006). An empirical comparison of supervised learning algorithms. *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 161-168.
