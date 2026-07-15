# Titanic Survival Prediction

A complete, end-to-end machine learning pipeline that predicts passenger survival on the Titanic using classical ML algorithms. This project demonstrates the full ML workflow: data cleaning, feature engineering, model training, evaluation, and interpretation.

## Overview

The goal of this project is to predict whether a passenger survived the Titanic disaster based on features like age, sex, passenger class, fare, and family size. It compares two classification algorithms — **Logistic Regression** and **Random Forest** — and evaluates them using multiple metrics beyond just accuracy.

## Dataset

The dataset used is the classic [Titanic dataset from Kaggle](https://www.kaggle.com/c/titanic/data), containing 891 passenger records with the following key columns:

| Column | Description |
|---|---|
| `Survived` | Target variable (0 = did not survive, 1 = survived) |
| `Pclass` | Passenger class (1st, 2nd, 3rd) |
| `Sex` | Passenger's sex |
| `Age` | Passenger's age |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Fare` | Ticket fare |
| `Embarked` | Port of embarkation (C, Q, S) |

## Tech Stack

- **Python 3**
- **pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **scikit-learn** — model training and evaluation
- **matplotlib / seaborn** — data visualization

## Project Structure

```
titanic-survival-prediction/
├── titanic_pipeline.py     # Main pipeline script
├── train.csv                # Dataset (not included — download from Kaggle)
├── plot_pclass.png          # Generated: survival rate by class
├── plot_sex.png              # Generated: survival rate by sex
├── plot_feature_importance.png  # Generated: feature importance chart
└── README.md
```

## Pipeline Steps

### 1. Load Data
Reads `train.csv` into a pandas DataFrame and checks the shape and missing values per column.

### 2. Data Cleaning
- Missing `Age` values are filled with the **median** age.
- Missing `Embarked` values are filled with the **mode** (most frequent port).
- Dropped columns with little/no predictive value or excessive missing data: `Cabin`, `Ticket`, `Name`, `PassengerId`.

### 3. Feature Engineering
- Created a new `FamilySize` feature (`SibSp + Parch + 1`).
- Encoded `Sex` as a binary value (male = 0, female = 1).
- One-hot encoded `Embarked` into separate binary columns.

### 4. Exploratory Visualization
Generates bar charts showing survival rate by passenger class and by sex, saved as PNG files.

### 5. Train/Test Split
Splits the cleaned dataset into 80% training data and 20% testing data (`random_state=42` for reproducibility).

### 6. Model Training
Trains two models on the training set:
- **Logistic Regression** — a simple, interpretable baseline classifier.
- **Random Forest** — an ensemble of 100 decision trees for improved accuracy.

### 7. Evaluation
Each model is evaluated on the unseen test set using:
- **Accuracy** — overall percentage of correct predictions
- **Precision** — correctness of positive ("survived") predictions
- **Recall** — how many actual survivors were correctly identified
- **F1 Score** — the balance between precision and recall
- **Confusion Matrix** — a breakdown of correct/incorrect predictions by type

### 8. Feature Importance
Extracts and visualizes which features the Random Forest model relied on most heavily when making predictions.

## How to Run

1. **Clone this repository**
   ```bash
   git clone https://github.com/Muhammad-Umair-developer/titanic-survival-prediction.git
   cd titanic-survival-prediction
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\Activate.ps1
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

4. **Download the dataset**
   Download `train.csv` from [Kaggle's Titanic competition page](https://www.kaggle.com/c/titanic/data) and place it in the project root folder.

5. **Run the pipeline**
   ```bash
   python titanic_pipeline.py
   ```

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | ~0.78–0.80 | — | — | — |
| Random Forest | ~0.80–0.83 | — | — | — |

*(Fill in your actual results after running the pipeline on your machine.)*

**Key insight:** `Sex`, `Fare`, and `Pclass` were consistently the strongest predictors of survival, reflecting the historical "women and children first" evacuation priority and the survival advantage of wealthier passengers.

## Key Takeaways

- Demonstrates a complete classical ML pipeline: cleaning → feature engineering → training → evaluation.
- Compares a simple linear model (Logistic Regression) against an ensemble model (Random Forest).
- Uses multiple evaluation metrics rather than relying on accuracy alone, which can be misleading on imbalanced data.
- Applies feature importance analysis to interpret *why* the model makes the predictions it does, not just *what* it predicts.

## Author

**Muhammad Umair**
[GitHub](https://github.com/Muhammad-Umair-developer) · [LinkedIn](https://linkedin.com/in/muhammad-umair-9b2972282)
