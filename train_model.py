import os
import joblib
import pandas as pd

os.makedirs("models", exist_ok=True)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("======================================")
print("Clinical Disease Diagnostics Engine")
print("======================================")

# Load Dataset
df = pd.read_csv("dataset/heart disease.csv")

print("\nDataset Loaded Successfully")

# Show First 5 Rows
print("\nFirst 5 Rows")
print(df.head())

# Dataset Shape
print("\nDataset Shape")
print(df.shape)

# Column Names
print("\nColumn Names")
print(df.columns)

# Dataset Information
print("\nDataset Information")
print(df.info())

# Missing Values
print("\nMissing Values")
print(df.isnull().sum())

# Duplicate Rows
print("\nDuplicate Rows")
print(df.duplicated().sum())

# Remove Duplicate Rows
df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates")
print(df.shape)

# Statistical Summary
print("\nStatistical Summary")
print(df.describe())

# Separate Features and Target
X = df.drop("target", axis=1)
y = df["target"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data :", X_train.shape)
print("Testing Data :", X_test.shape)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed Successfully")


# ============================
# SVM Model
# ============================

print("\nTraining SVM Model...")

svm_model = SVC(probability=True, random_state=42)

svm_model.fit(X_train, y_train)

svm_prediction = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_prediction)

print("SVM Accuracy:", round(svm_accuracy * 100, 2), "%")

# ============================
# Random Forest
# ============================

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_prediction)

print("Random Forest Accuracy:", round(rf_accuracy * 100, 2), "%")

# ============================
# XGBoost
# ============================

print("\nTraining XGBoost...")

xgb_model = XGBClassifier(
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)

xgb_prediction = xgb_model.predict(X_test)

xgb_accuracy = accuracy_score(y_test, xgb_prediction)

print("XGBoost Accuracy:", round(xgb_accuracy * 100, 2), "%")

print("\n========== Model Comparison ==========")

print("SVM            :", round(svm_accuracy * 100, 2), "%")
print("Random Forest  :", round(rf_accuracy * 100, 2), "%")
print("XGBoost        :", round(xgb_accuracy * 100, 2), "%")

print("\nClassification Report")

print(classification_report(y_test, rf_prediction))

print("\nConfusion Matrix")

print(confusion_matrix(y_test, rf_prediction))

# ==========================================
# Part 3 : Best Model Selection
# ==========================================

print("\nSelecting Best Model...")

accuracy = {
    "SVM": svm_accuracy,
    "Random Forest": rf_accuracy,
    "XGBoost": xgb_accuracy
}

best_model_name = max(accuracy, key=accuracy.get)

print("Best Model :", best_model_name)

# Save Best Model

if best_model_name == "SVM":
    joblib.dump(svm_model, "models/best_model.pkl")

elif best_model_name == "Random Forest":
    joblib.dump(rf_model, "models/best_model.pkl")

else:
    joblib.dump(xgb_model, "models/best_model.pkl")

print("Best Model Saved Successfully")

# Save All Models

joblib.dump(svm_model, "models/svm_model.pkl")

joblib.dump(rf_model, "models/random_forest_model.pkl")

joblib.dump(xgb_model, "models/xgboost_model.pkl")

print("All Models Saved Successfully")

# Save Scaler

joblib.dump(scaler, "models/scaler.pkl")

print("Scaler Saved Successfully")

print("\n===================================")
print(" Completed Successfully")
print("===================================")