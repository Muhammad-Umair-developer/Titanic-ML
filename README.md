# Titanic: Machine Learning from Disaster 🚢

This repository contains a complete, end-to-end Machine Learning pipeline to solve the classic **Titanic: Machine Learning from Disaster** classification problem. The objective is to build a predictive model that answers the question: *"What sorts of people were more likely to survive?"* using passenger data (ie. name, age, gender, socio-economic class, etc.).

## 📌 Project Overview
The pipeline is structured into two main sequential phases:
1. **Phase 1: Load, Clean, and Train:** Performs data ingestion, preprocessing, robust handling of missing values, feature engineering, exploratory visualizations, model training, and rigorous evaluation.
2. **Phase 2: Predict the Future:** Cleans unseen production/test data dynamically using training distributions, aligns feature schemas, and generates a Kaggle-compliant submission file.

---

## 🏗️ Pipeline Architecture & Workflow

```
       [ train.csv ]                       [ test.csv ]
            │                                    │
    ┌───────┴───────┐                    ┌───────┴───────┐
    │  Data Cleaning│                    │  Data Cleaning│
    │  & Imputation │                    │  (Uses Train  │
    └───────┬───────┘                    │   Medians)    │
            │                            └───────┬───────┘
  ┌─────────┴─────────┐                          │
  │Feature Engineering│                          │
  └─────────┬─────────┘                          │
            ├───> [ Save Artifacts/Plots ]       │
            │                                    │
   ┌────────┴────────┐                   ┌───────┴───────┐
   │Model Training & │                   │ Schema Alignment
   │   Evaluation    │                   │   & Mapping   │
   └────────┬────────┘                   └───────┬───────┘
            │                                    │
            │ 1. Logistic Regression             │
            │ 2. Random Forest                   │
            │                                    │
            └───────────────┬────────────────────┘
                            ▼
                [ Final Predictions (RF) ]
                            │
                            ▼
              [ titanic_submission.csv ]
```

### 🔹 Phase 1: Ingestion, Cleaning, and Model Exploration
* **Data Imputation:** 
  * Replaces missing `Age` values with the training dataset's **median**.
  * Replaces missing `Embarked` entries with the training dataset's **mode**.
  * Dynamic medians and modes are cached during training to ensure no data leakage occurs when processing test sets.
* **Feature Dropping:** Irrelevant or text-heavy columns with sparse identifiers (`Cabin`, `Ticket`, `Name`, `PassengerId`) are safely dropped to minimize noise.
* **Feature Engineering:**
  * **`FamilySize`:** Synthesized by combining `SibSp` (siblings/spouses) + `Parch` (parents/children) + `1` (the passenger themselves).
  * **Categorical Encoding:** `Sex` maps binarily (`male` $ightarrow$ 0, `female` $ightarrow$ 1). `Embarked` is transformed using one-hot encoding via dummy variables, dropping the first category to avoid multicollinearity.
* **Data Splitting:** Data is partitioned into an `80/20` train-test split using a fixed `random_state=42` to guarantee reproducibility.
* **Model Exploration:** Trains both a **Logistic Regression** classifier (max iterations expanded to 1,000 for convergence) and a **Random Forest Classifier** (100 estimators).

### 🔹 Phase 2: Scoring & Prediction (`test.csv`)
* **Production Robustness:** Explicitly handles edge cases like missing features in the test set (e.g., `Fare`), filling them dynamically with the training distribution's median values.
* **Schema Enforcement:** Aligns test columns exactly to match the order and structure expected by the trained models (`X.columns`), preventing structural runtime exceptions.
* **Output:** Generates `titanic_submission.csv` mapping `PassengerId` to the predicted survival target variable (`Survived`).

---

## 📊 Visualizations Generated
The script automatically generates and outputs three descriptive high-resolution analytical plots:
1. `plot_pclass.png`: Bar plot charting the survival rates stratified across socio-economic classes ($1^{st}, 2^{nd}, 3^{rd}$).
2. `plot_sex.png`: Bar plot charting survival rate variances between genders.
3. `plot_feature_importance.png`: A comprehensive horizontal bar chart illustrating the relative weights/importance of features extracted from the Random Forest model.

---

## 📈 Performance Metrics Tracking
The framework outputs key binary classification performance matrices for both models during runtime:
* **Accuracy:** The percentage of total correct predictions.
* **Precision:** The quality of positive predictions (True Positives / Predicted Positives).
* **Recall:** The sensitivity or capacity to detect all actual survivors.
* **F1 Score:** The harmonic mean of Precision and Recall.
* **Confusion Matrix:** Block breakdowns separating True Negatives, False Positives, False Negatives, and True Positives.

---

## 🛠️ Requirements & Setup

### Prerequisites
Make sure your development environment has python 3.7+ installed. 

### Dependencies
Install all structural libraries via `pip`:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Repository Structure File Check
Ensure your working directory contains the two primary source dataset files before running the pipeline:
```
├── train.csv                # Labeled training dataset
├── test.csv                 # Unlabeled test dataset
└── titanic_pipeline.py      # Main project executable code
```

---

## 🚀 How to Run the Pipeline

Simply execute the script from your terminal:
```bash
python titanic_pipeline.py
```

### Output Summary Log
Upon execution, you will see explicit summary statements printed to your console:
```text
Training Data Shape: (891, 12)

Logistic Regression
Accuracy: 0.821
...

Random Forest
Accuracy: 0.815
...

Done with Training. Plots saved as PNG files.

Loading test.csv and preparing final predictions...
Success! 'titanic_submission.csv' has been generated.
```

Your artifacts, diagnostic charts, and final predictions submission sheets will be fully generated within the same workspace directory.
