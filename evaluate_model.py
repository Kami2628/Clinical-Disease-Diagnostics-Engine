import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# Load model

model = joblib.load(
    "models/best_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


# Load dataset

data = pd.read_csv(
    "dataset/heart disease.csv"
)

print(data.columns)




# Separate features

X = data.drop(
    "target",
    axis=1
)


y = data["target"]



# Scaling

X = scaler.transform(X)



# Prediction

prediction = model.predict(X)


probability = model.predict_proba(X)[:,1]



print("\n===== Model Evaluation =====")


print(
    "Accuracy:",
    accuracy_score(y,prediction)
)


print(
    "Precision:",
    precision_score(y,prediction)
)


print(
    "Recall:",
    recall_score(y,prediction)
)


print(
    "F1 Score:",
    f1_score(y,prediction)
)


print(
    "ROC AUC:",
    roc_auc_score(y,probability)
)



print("\nConfusion Matrix")

print(
    confusion_matrix(y,prediction)
)



print("\nClassification Report")

print(
    classification_report(y,prediction)
)