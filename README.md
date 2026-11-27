# Predicting Bank Customer Term Deposit Subscription Using Machine Learning

## Project Overview
This academic Machine Learning project builds an end-to-end **binary classification** pipeline to predict—before a telemarketing phone call is placed—whether a bank customer will subscribe to a term deposit (`y = yes` or `no`). The implementation emphasizes leak-free preprocessing, handling of `'unknown'` categorical entries, class-imbalance awareness, and fair model comparison using Precision, Recall, F1 Score, ROC-AUC, and Confusion Matrices.

## Problem Type
- **Supervised Learning:** Binary Classification (`y`: `'yes'` = 1, `'no'` = 0)
- **Key Domain Constraint:** The `duration` feature (call length in seconds) is excluded before modeling because it is only known after a call ends and would cause severe target leakage in a pre-call prediction system.

## Dataset Information & Attribution
- **Dataset:** Bank Marketing Dataset (`bank-full.csv`)
- **Records & Features:** 45,211 instances and 17 columns (16 input attributes + 1 binary target `y`)
- **Class Distribution:** 39,922 `no` (88.30%) and 5,289 `yes` (11.70%), an imbalance ratio of 7.55:1
- **Source:** UCI Machine Learning Repository (Dataset ID: 222) — https://archive.ics.uci.edu/dataset/222/bank+marketing (Archive: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)
- **Original Citation:** Moro, S., Laureano, R., & Cortez, P. (2011). *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*. In Proceedings of the European Simulation and Modelling Conference (ESM'2011), pp. 117–121.
- The original dataset files in `dataset/raw/` are preserved unmodified.

## Technologies Used
- **Language:** Python 3.13
- **Data & Scientific Computing:** `pandas`, `numpy`, `scipy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `StratifiedKFold`, `LogisticRegression`, `RandomForestClassifier`, `SVC`)
- **Notebook & Reporting:** `jupyter`, `nbconvert`, `reportlab`

## Project Folder Structure
```text
ML Project/
│
├── dataset/
│   └── raw/
│       ├── bank+marketing.zip
│       ├── bank-additional.zip
│       ├── bank-full.csv          # Original dataset (preserved unmodified)
│       ├── bank-names.txt         # Official UCI metadata & attribution
│       ├── bank.csv
│       └── bank.zip
│
├── notebooks/
│   └── ML_Project.ipynb           # Main fully executed Jupyter Notebook
│
├── reports/
│   └── ML_Project_Report.pdf      # Comprehensive academic project report
│
├── visualizations/                # Generated EDA and model evaluation figures
│
├── README.md
└── requirements.txt
```

## Installation & Setup
1. Clone or open the project directory:
   ```bash
   cd "ML Project"
   ```
2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
3. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Launch and Execute the Notebook
1. Launch Jupyter Notebook from the project root:
   ```bash
   jupyter notebook notebooks/ML_Project.ipynb
   ```
   *(Or open `notebooks/ML_Project.ipynb` in JupyterLab / VS Code.)*
2. To re-execute the notebook cleanly from a fresh kernel inside Jupyter, select **Kernel -> Restart & Run All**.
3. Alternatively, execute headlessly from the command line:
   ```bash
   python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/ML_Project.ipynb
   ```
   *(Note: RBF-kernel SVM training on 36,168 training rows takes roughly 5–6 minutes.)*

## Summary of Implemented Algorithms & Actual Results
All models were wrapped in `scikit-learn` `Pipeline` objects with `ColumnTransformer` (median imputation + `StandardScaler` for numerical features; mode imputation + `OneHotEncoder` for categorical features) and `class_weight='balanced'` on a stratified 80:20 train-test split (`random_state=42`, excluding `duration`):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** (`max_depth=15, min_samples_leaf=5`) | **0.8418** | **0.3841** | 0.5841 | **0.4634** | **0.8029** | 2.62 |
| **SVM (RBF Kernel)** | 0.8359 | 0.3747 | 0.6021 | 0.4619 | 0.7913 | 345.82 |
| **Logistic Regression** | 0.7542 | 0.2656 | **0.6238** | 0.3726 | 0.7722 | 0.52 |

**Best Model:** **Random Forest Classifier**, achieving the highest ROC-AUC (`0.8029`) and highest F1 Score (`0.4634`) while training in under 3 seconds.
