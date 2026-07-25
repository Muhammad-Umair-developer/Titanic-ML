import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =====================================================================
# PHASE 1: LOAD, CLEAN, AND TRAIN (Using train.csv)
# =====================================================================

# ---------- Step 1: Load data ----------
df = pd.read_csv('train.csv')
print("Training Data Shape:", df.shape)

# ---------- Step 2: Clean data ----------
# Store the median and mode from training data so we can use them on test data later!
age_median = df['Age'].median()
embarked_mode = df['Embarked'].mode()[0]

df['Age'] = df['Age'].fillna(age_median)
df['Embarked'] = df['Embarked'].fillna(embarked_mode)
df = df.drop(['Cabin', 'Ticket', 'Name', 'PassengerId'], axis=1)

# ---------- Step 3: Feature engineering ----------
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# ---------- Step 4: Explore (save plots) ----------
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Passenger Class')
plt.savefig('plot_pclass.png')
plt.close()

sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Sex')
plt.savefig('plot_sex.png')
plt.close()

# ---------- Step 5: Train/test split ----------
X = df.drop('Survived', axis=1)
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- Step 6: Train models ----------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# ---------- Step 7: Evaluate ----------
for name, model in [('Logistic Regression', log_model), ('Random Forest', rf_model)]:
    preds = model.predict(X_test)
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Precision:", precision_score(y_test, preds))
    print("Recall:", recall_score(y_test, preds))
    print("F1 Score:", f1_score(y_test, preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

# ---------- Step 8: Feature importance ----------
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).plot(kind='bar')
plt.title('Feature Importance (Random Forest)')
plt.tight_layout()
plt.savefig('plot_feature_importance.png')
plt.close()

print("\nDone with Training. Plots saved as PNG files.")


# =====================================================================
# PHASE 2: PREDICT THE FUTURE (Using test.csv)
# =====================================================================
print("\nLoading test.csv and preparing final predictions...")

# 1. Load the test dataset
test_df = pd.read_csv('test.csv')

# 2. Keep PassengerId safely tucked away for the Kaggle submission sheet
test_passenger_ids = test_df['PassengerId']

# 3. Clean test data using the EXACT same logic as training data
test_df['Age'] = test_df['Age'].fillna(age_median)
test_df['Embarked'] = test_df['Embarked'].fillna(embarked_mode)

# CRUCIAL FIX: test.csv has a missing value in the 'Fare' column that train.csv didn't have!
fare_median = X_train['Fare'].median()
test_df['Fare'] = test_df['Fare'].fillna(fare_median)

# Drop identical structural columns
test_df = test_df.drop(['Cabin', 'Ticket', 'Name', 'PassengerId'], axis=1)

# 4. Feature engineering on test data
test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1
test_df['Sex'] = test_df['Sex'].map({'male': 0, 'female': 1})
test_df = pd.get_dummies(test_df, columns=['Embarked'], drop_first=True)

# 5. Make sure columns match perfectly
# (Ensures that the order of columns in test matching the order our model expects)
X_test_final = test_df[X.columns]

# 6. Generate final predictions (Using Random Forest since it usually scores higher)
final_predictions = rf_model.predict(X_test_final)

# 7. Format according to Kaggle instructions and save
submission = pd.DataFrame({
    'PassengerId': test_passenger_ids,
    'Survived': final_predictions
})

submission.to_csv('titanic_submission.csv', index=False)
print("Success! 'titanic_submission.csv' has been generated.")