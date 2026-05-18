# 🔍 AI-Powered Fraud Detection Dashboard

An intelligent fraud detection system built using Machine Learning and Explainable AI (XAI). This project predicts potentially fraudulent financial transactions and provides interactive visual insights with explainable predictions using SHAP.

## 🚀 Project Overview

Financial fraud detection is a major challenge in online transactions. This project uses machine learning techniques to identify suspicious transactions and provide transparent explanations behind predictions.

The dashboard includes:

- Real-time fraud monitoring
- Transaction exploration and filtering
- Risk tier classification
- Explainable AI using SHAP
- Interactive visual analytics

---

## ✨ Features

### 📊 Operations Overview
- Total transactions count
- Total fraud cases
- Detection rate
- Critical risk transactions
- Average fraud probability

### 🔎 Transaction Explorer
- Search transactions by index
- Filter by risk level
- Fraud probability analysis
- Interactive transaction visualization

### 🧠 SHAP Explainability
- Global feature importance
- Transaction-level SHAP waterfall plots
- Human-readable explanation of predictions
- Understand why a transaction was marked as fraud

---

## 🏗️ Tech Stack

### Frontend
- Streamlit

### Machine Learning
- LightGBM
- SHAP

### Data Processing
- Pandas
- NumPy

### Visualization
- Plotly
- Matplotlib

### Model Storage
- Pickle

---

## 📁 Project Structure

```bash
Fraud-Detection-Dashboard/
│
├── analysis.ipynb              # Data preprocessing & model training
├── app.py                      # Streamlit dashboard
├── model.pkl                   # Saved trained model
├── results.csv                 # Prediction results
├── requirements.txt            # Required dependencies
├── README.md                   # Project documentation
│
└── assets/
      └── screenshots/
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Fraud-Detection-Dashboard.git
```

Move into project folder:

```bash
cd Fraud-Detection-Dashboard
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 📌 Required Libraries

```txt
streamlit
pandas
numpy
pickle
plotly
shap
matplotlib
lightgbm
scikit-learn
```

---

## 📈 Model Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Engineering
4. Train LightGBM Model
5. Fraud Probability Prediction
6. Risk Tier Classification
7. SHAP Explainability
8. Dashboard Visualization

---

## 🎯 Risk Categories

| Risk Tier | Description |
|------------|-------------|
| 🔴 Critical Risk | Very high fraud probability |
| 🟡 Suspicious | Medium risk transaction |
| 🟢 Clear | Low fraud probability |

---

## 📷 Dashboard Preview

Add screenshots here:

### Overview Page
![Overview](assets/screenshots/overview.png)

### Transaction Explorer
![Explorer](assets/screenshots/explorer.png)

### SHAP Explanation
![SHAP](assets/screenshots/shap.png)

---

## 💡 Future Improvements

- Real-time API deployment
- Deep learning models
- User authentication
- Fraud alert notifications
- Cloud deployment
- Live transaction streaming

---

## 👨‍💻 Author

Aaryan Kumar

B.Tech CSE | AI/ML Enthusiast

L

---

## ⭐ If you like this project

Give it a star on GitHub and support the project.
