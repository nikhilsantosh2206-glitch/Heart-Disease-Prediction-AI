# ❤️ Heart Disease Prediction AI

An AI-powered Machine Learning web application that predicts the risk of heart disease based on patient health parameters. The system uses a trained machine learning model and provides real-time predictions through an interactive Flask web interface.

---

## 📌 Project Overview

Heart Disease Prediction AI helps users estimate the likelihood of heart disease by entering medical attributes such as age, blood pressure, cholesterol level, heart rate, and other clinical factors.

The application uses Machine Learning algorithms trained on the UCI Heart Disease dataset and provides predictions through a user-friendly dashboard with risk probability estimation.

---

## 🚀 Features

- ❤️ Heart Disease Risk Prediction
- 🤖 Machine Learning-Based Classification
- 📊 Risk Probability Prediction
- 🌐 Flask Web Application
- 🧹 Automatic Data Preprocessing Pipeline
- 🔄 Missing Value Handling
- 📈 Feature Scaling & Encoding
- 🎨 Responsive Bootstrap UI
- ⚡ Real-Time Prediction
- 🚀 Deployment Ready

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Joblib

### Web Development
- Flask
- HTML5
- CSS3
- Bootstrap 5

---

## 📂 Project Structure

```text
HEART-DISEASE-PREDICTION-AI/
│
├── app.py
├── train_pipeline.py
├── heart_pipeline.pkl
├── heart_disease_uci.csv
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── screenshots/
│   └── app-preview.png
│
└── README.md
```

---

## 📊 Dataset

This project uses the UCI Heart Disease Dataset containing patient health information such as:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise-Induced Angina
- Oldpeak
- Slope
- Number of Major Vessels (CA)
- Thalassemia

### Target Variable

- **0** → No Heart Disease
- **1–4** → Presence of Heart Disease

---

## 📸 Application Preview

### Heart Disease Prediction AI Dashboard

<img src="screenshots/app-preview.png" width="100%" alt="Heart Disease Prediction AI Dashboard">

### Features Shown

- Heart Disease Prediction
- Risk Probability Score
- Bootstrap Dashboard UI
- Real-Time Prediction
- Interactive User Interface

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/heart-disease-prediction-ai.git
cd heart-disease-prediction-ai
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train_pipeline.py
```

Example Output:

```text
Accuracy: 0.56
Model saved successfully!
```

---

## ▶️ Run the Application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

---

## 📈 Machine Learning Pipeline

The project uses a Scikit-learn Pipeline consisting of:

1. Missing Value Imputation
2. One-Hot Encoding
3. Feature Scaling
4. Random Forest Classification

### Benefits

- Automatic preprocessing
- Reduced code complexity
- Prevention of feature mismatch issues
- Easy deployment and maintenance

---

## 🎯 Future Enhancements

- XGBoost Model Integration
- Hyperparameter Tuning
- Model Comparison Dashboard
- Interactive Risk Visualization Charts
- PDF Report Generation
- User Authentication System
- Database Integration
- Cloud Deployment (Render/AWS/Azure)

---

## 📜 License

This project is intended for educational and learning purposes.
