# 📊 Customer Churn Prediction Dashboard

## 🚀 Project Overview

This project is an **Machine Learning system** that predicts whether a customer is likely to churn (leave the service) based on their demographic, service usage, and billing information.

The system includes:

* Data preprocessing pipeline
* Machine Learning model training
* Feature scaling and encoding
* Interactive web-based dashboard using Streamlit

---

## 🎯 Problem Statement

Customer churn is a major challenge in industries like telecom, banking, and SaaS.
This project aims to **predict churn behavior in advance**, helping businesses:

* Reduce customer loss
* Improve retention strategies
* Increase revenue

---

## 📁 Dataset Information

* **Dataset Name:** Telco Customer Churn Dataset
* **Source:** Kaggle
* **File Used:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

### 📊 Features Included:

The dataset contains **20+ features**, including:

#### 👤 Customer Information

* Gender
* Senior Citizen
* Partner
* Dependents

#### 📞 Services

* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies

#### 💳 Billing Details

* Contract Type
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges

#### 🎯 Target Variable

* **Churn** → Whether the customer left (Yes/No)

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing

* Removed unnecessary columns (`customerID`)
* Converted `TotalCharges` to numeric
* Handled missing values
* Encoded categorical features using Label Encoding

---

### 2️⃣ Model Building

* Algorithm used: **Logistic Regression**
* Train-test split: 80-20
* Feature scaling using **StandardScaler**

---

### 3️⃣ Model Evaluation

* Accuracy achieved: ~78–82%
* Evaluated using:

  * Accuracy score
  * Predictions on test data

---

### 4️⃣ Model Persistence

Saved the following using `joblib`:

* Trained model (`churn_model.pkl`)
* Scaler (`scaler.pkl`)
* Feature columns (`columns.pkl`)
* Feature importance (`importance.pkl`)

---

### 5️⃣ Web Application (Streamlit UI)

Built an interactive dashboard that allows users to:

* Input customer details
* Predict churn probability
* View real-time prediction results
* Visualize feature importance

---
## 📸 Project Screenshots

### Dashboard UI
![UI](assets/ui.png)

### Prediction Result
![Prediction](assets/prediction.png)

### Feature Importance
![Graph](assets/graph.png)
---

## 🌐 Application Features

* 🎨 Clean dashboard UI with structured layout
* 📊 Churn probability display
* 📈 Feature importance visualization
* ⚡ Real-time predictions
* 🧠 End-to-end ML pipeline integration

---

## ▶️ How to Run the Project

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Train the model

```bash
python src/train.py
```

### 3️⃣ Run the app

```bash
streamlit run app.py
```

---

## 📦 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Joblib

---

## 📊 Feature Importance

The project includes a feature importance visualization based on model coefficients, helping understand:

* Which factors influence churn the most
* How customer behavior impacts predictions

---

## 💼 Key Learnings

* Building an end-to-end ML pipeline
* Handling real-world data preprocessing
* Feature encoding and scaling
* Model deployment using Streamlit
* Debugging feature mismatch issues
* Improving UI for better user experience

---

## 🚀 Future Improvements

* Use advanced models (Random Forest, XGBoost)
* Add hyperparameter tuning
* Deploy on cloud (Streamlit Cloud / AWS / Render)
* Add more advanced visualizations
* Improve model accuracy

