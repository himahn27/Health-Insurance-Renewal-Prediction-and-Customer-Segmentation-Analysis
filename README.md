# 🏥 Health Insurance Renewal Prediction and Customer Segmentation Analysis

## 📌 Project Overview
This project predicts whether a customer will renew their health insurance policy and groups customers into meaningful segments using machine learning techniques.

It helps insurance companies:
- Identify customers likely to not renew
- Take proactive retention actions
- Understand customer behavior through segmentation

---

## 🎯 Objectives
- Build a machine learning model to predict policy renewal
- Segment customers using clustering techniques
- Compare multiple ML models and select the best one
- Provide a reusable prediction pipeline

---

## 🧠 Machine Learning Tasks

### 1️⃣ Insurance Renewal Prediction (Classification)
- **Target Variable:** `Renewal`
- **Models Used:**
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost
- **Evaluation Metrics:**
  - Accuracy
  - Precision
  - Recall
  - F1-score

### 2️⃣ Customer Segmentation (Clustering)
- **Algorithm:** KMeans
- **Purpose:** Group customers based on similar characteristics for targeted strategies

---

## 📂 Project Structure
```
├── Final_Dataset.csv
├── train_models.py
├── segmentation.py
├── main.py
├── predict.py
├── best_renewal_model.pkl
├── requirements.txt
```
