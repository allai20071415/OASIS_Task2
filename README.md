# TASK 2 — Wine Quality Prediction

A complete, runnable machine-learning project comparing **Random Forest, SGDClassifier, and SVC** for wine-quality classification.

## Included
- `run_project.py` — end-to-end executable pipeline
- `Wine_Quality_Task_2.ipynb` — Jupyter Notebook version of the analysis
- `requirements.txt` — dependencies
- `data/WineQT-selected-columns.csv` — the CSV supplied for this task
- `outputs/` — generated plots, reports and comparison table
- `models/` — saved trained models

## Important note about the supplied CSV
The supplied `WineQT-selected-columns.csv` currently contains 124 rows and 10 feature columns, but all 124 rows are empty and it has **no `quality` target column**. The pipeline therefore validates the local file and, when it is unusable, automatically attempts to download the official UCI Wine Quality dataset.

The UCI dataset contains physicochemical measurements and a quality score; the UCI repository states that the quality target is ordered and imbalanced. Source: https://archive.ics.uci.edu/dataset/186/wine+quality

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_project.py
```

The script will:
1. Load/validate the local CSV.
2. Fall back to the UCI Wine Quality dataset if the local file is invalid.
3. Inspect structure and class distribution.
4. Produce EDA plots and a correlation heatmap.
5. Convert quality to 3 classes:
   - Low: quality <= 5
   - Medium: quality == 6
   - High: quality >= 7
6. Use a stratified 80/20 train-test split.
7. Train Random Forest, SGDClassifier and SVC.
8. Evaluate accuracy, classification report and confusion matrices.
9. Produce Random Forest feature importance.
10. Save a side-by-side model comparison CSV and trained models.

## If internet access is unavailable
Place a valid Wine Quality CSV containing a `quality` column in `data/WineQT-selected-columns.csv`, or edit `LOCAL_DATA` in `run_project.py` to point to another valid CSV.

For a code-only smoke test:
```bash
python run_project.py --smoke-test
```

## Model/deployment choice
The pipeline selects the best model primarily by test accuracy, while also reporting macro-F1. Because the dataset is imbalanced, the report explicitly discusses why accuracy alone can be misleading. For deployment, the final recommendation should consider both overall accuracy and minority-class performance.

## Reference
Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality. UCI Machine Learning Repository. DOI: 10.24432/C56S3T.
