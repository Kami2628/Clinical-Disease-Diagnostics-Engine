# 🏥 Clinical Disease Diagnostics Engine

## 📌 Project Overview

Clinical Disease Diagnostics Engine is an AI-based healthcare prediction system that uses Machine Learning techniques to analyze patient health parameters and predict the risk of heart disease.

The project applies supervised machine learning algorithms and provides an interactive Streamlit dashboard where users can enter patient information and receive real-time disease risk predictions with probability scores.

---

## 🎯 Project Objectives

* Develop an AI-based heart disease prediction system
* Apply supervised machine learning classification algorithms
* Compare and evaluate different model performances
* Generate disease probability predictions
* Build an interactive web dashboard using Streamlit

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Joblib
* Matplotlib
* Streamlit

---

## 🤖 Machine Learning Models

The project uses supervised classification algorithms:

* Support Vector Machine (SVM)
* Random Forest
* XGBoost

The best-performing model is saved and integrated with the Streamlit application for real-time prediction.

---

## 📂 Project Structure

```
Clinical_Disease_Diagnostics_Engine/

│
├── app.py
├── train_model.py
├── evaluate_model.py
├── visualization.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── heart disease.csv
│
└── models/
    ├── best_model.pkl
    └── scaler.pkl
```

---

## 📊 Dataset Information

Dataset Used:

**Heart Disease Dataset**

### Features:

* Age
* Gender
* Chest Pain Type
* Resting Blood Pressure
* Cholesterol
* Fasting Blood Sugar
* Rest ECG
* Maximum Heart Rate
* Exercise Induced Angina
* Old Peak
* Slope
* Major Vessels
* Thal

### Target:

* 0 → No Heart Disease
* 1 → Heart Disease

---

## 📈 Model Performance

Evaluation results:

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 89.77% |
| Precision | 89.88% |
| Recall    | 91.51% |
| F1 Score  | 90.69% |
| ROC AUC   | 95.85% |

---

## 🚀 Features

### Streamlit Dashboard

The web application provides:

✅ Patient health data input
✅ Heart disease risk prediction
✅ Disease probability percentage
✅ Risk level classification
✅ Patient summary display
✅ Interactive visualization

---

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

---

### 2. Move into Project Folder

```bash
cd Clinical_Disease_Diagnostics_Engine
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Run Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser:

```
http://localhost:8501
```

---

## 📌 Model Training

To train the model:

```bash
python train_model.py
```

The trained model files are saved inside:

```
models/
```

---

## 📌 Model Evaluation

Run:

```bash
python evaluate_model.py
```

This generates:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC AUC
* Confusion Matrix

---

## 📊 Visualization

Run:

```bash
python visualization.py
```

It generates:

* Confusion Matrix
* ROC Curve

---

## 👨‍💻 Developer

**Kami Khan**

Machine Learning Project
Clinical Disease Diagnostics Engine
