# ============================================
# Clinical Disease Diagnostics Engine
# Part 1 : Data Loading & Preprocessing
# ============================================

# Import Libraries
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

print("\nPart 1 Completed Successfully")