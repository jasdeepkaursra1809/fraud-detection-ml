# 💳 Credit Card Fraud Detection System (ML + FastAPI + Frontend)

## 🚀 Project Overview

This project is a Machine Learning based Credit Card Fraud Detection System that predicts whether a transaction is fraudulent or not.
The project includes model training, handling imbalanced data, API development using FastAPI, and a frontend UI for real-time prediction.

This project demonstrates real-world ML pipeline development similar to banking and payment fraud detection systems.

---

## 🔥 Features

* Machine Learning fraud detection model
* SMOTE for imbalanced dataset handling
* RandomForest classifier with tuning
* Model evaluation (Accuracy, Precision, Recall, ROC-AUC)
* FastAPI backend for prediction API
* Frontend UI for user input
* Probability-based fraud detection
* Ready for deployment

---

## 📂 Project Structure

```
fraud-detection-ml
│
├── backend
│   └── app.py
│
├── model
│   ├── fraud_model.pkl
│   └── scaler.pkl
│
├── notebook
│   └── fraud.ipynb
│
├── frontend
│   └── index.html
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

Dataset used: Credit Card Fraud Detection Dataset
Source: Kaggle

The dataset contains highly imbalanced transactions where fraud cases are very rare.

---

## ⚙️ Technologies Used

* Python
* Scikit-learn
* Pandas / NumPy
* SMOTE (imbalanced-learn)
* FastAPI
* Uvicorn
* HTML / JavaScript
* Joblib

---

## 🧠 Machine Learning Pipeline

1. Data preprocessing
2. Train-test split
3. SMOTE for imbalance handling
4. Feature scaling using StandardScaler
5. Model training (RandomForest)
6. Model evaluation
7. Save model & scaler
8. Load model in FastAPI
9. Predict via API
10. Frontend UI integration

---

## 📈 Model Evaluation

Metrics used:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Fraud detection uses probability threshold instead of default prediction.

---

## ▶️ Run Backend

```
cd backend
python -m uvicorn app:app --reload --port 8001
```

Open:

```
http://127.0.0.1:8001/docs
```

---

## ▶️ Run Frontend

Open:

```
frontend/index.html
```

Enter 30 values and click Predict.

---

## 🌐 API Endpoint

POST /predict

Input:

```
{
  "data": [30 values]
}
```

Output:

```
{
  "prediction": 0,
  "fraud_probability": 0.02
}
```

---

## 💡 Why this project is important

This project demonstrates:

* Real-world ML workflow
* Handling imbalanced datasets
* Backend API integration
* Frontend + ML integration
* Deployment-ready structure

Suitable for:

* Software Engineer roles
* Machine Learning roles
* Data Science roles
* Backend Developer roles

---

## 👨‍💻 Author
