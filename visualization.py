import pandas as pd
import joblib

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


# Load Model

model = joblib.load(
    "models/best_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


# Load Dataset

data = pd.read_csv(
    "dataset/heart disease.csv"
)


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



# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(
    y,
    prediction
)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Healthy",
        "Disease"
    ]
)


disp.plot()

plt.title(
    "Heart Disease Confusion Matrix"
)

plt.show()



# ==========================
# ROC Curve
# ==========================

fpr, tpr, threshold = roc_curve(
    y,
    probability
)


roc_auc = auc(
    fpr,
    tpr
)


plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.2f}"
)


plt.plot(
    [0,1],
    [0,1]
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC Curve"
)


plt.legend()

plt.show()