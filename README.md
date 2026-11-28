# Fraud Detection in Financial Transactions Using Deep Learning

<p align="center">
  <strong>An AI-powered web application for detecting fraudulent financial transactions using Artificial Neural Networks (ANN).</strong>
</p>

## 📌 Project Overview

Fraud Detection in Financial Transactions Using Deep Learning is a web-based application designed to identify potentially fraudulent financial transactions.

The system uses an Artificial Neural Network (ANN) model to analyze transaction data and classify transactions as **Genuine** or **Fraudulent**. It also displays fraud probability and provides a dashboard for reviewing prediction results.

## 🎯 Objectives

- Detect fraudulent financial transactions using Deep Learning.
- Classify transactions as Genuine or Fraudulent.
- Display the probability of fraud for each transaction.
- Maintain transaction records using SQLite.
- Provide a user-friendly dashboard for analyzing results.

## ✨ Key Features

- **CSV Upload:** Upload transaction datasets for analysis.
- **Fraud Prediction:** Predict fraudulent transactions using an ANN model.
- **Fraud Probability:** Display the probability associated with each prediction.
- **Dashboard:** Visualize transaction statistics using charts.
- **Transaction History:** View, search and filter transaction records.
- **Transaction Details:** View individual transaction information.
- **Delete Records:** Remove unwanted transaction records.
- **Model Performance:** View model evaluation metrics.

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend | Flask |
| Deep Learning | TensorFlow / Keras |
| Machine Learning Tools | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Development Environment | Visual Studio Code |

## 🧠 System Architecture

1. **Dataset Input:** Transaction data is provided through a CSV file.
2. **Data Preprocessing:** Transaction features are prepared and scaled.
3. **Deep Learning Model:** An ANN model analyzes the transaction features.
4. **Prediction:** The model predicts whether a transaction is Genuine or Fraudulent.
5. **Database Storage:** Prediction results are stored in SQLite.
6. **Web Dashboard:** Users can view predictions, statistics and transaction history.

## 📂 Project Structure

```text
Fraud_Detection_Project/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── model/
│   ├── fraud_model.keras
│   ├── scaler.pkl
│   ├── threshold.json
│   └── metrics.json
│
├── templates/
├── static/
├── dataset/
└── database/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ayushhkashyap/Fraud-Detection-Using-Deep-Learning.git
```

### 2. Open the project folder

```bash
cd Fraud-Detection-Using-Deep-Learning
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the dataset

Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside the `dataset/` folder.

### 7. Run the application

```bash
python app.py
```

### 8. Open in your browser

```text
http://127.0.0.1:5000
```

## 📊 Dataset

**Dataset:** Credit Card Fraud Detection

The dataset contains transaction information, including:

- Time
- V1 to V28
- Amount
- Class (target label)

The dataset is used for training and evaluating the fraud detection model.

## 📸 Application Screenshots

Screenshots of the application can be added here:

- Home Page
- Dashboard
- Transaction History
- Transaction Details
- Model Performance

## 🚀 Future Enhancements

- Real-time fraud detection.
- User authentication and authorization.
- Improved model accuracy and evaluation.
- Email alerts for suspicious transactions.
- Deployment to a cloud platform.

## 👨‍💻 Developer

**Ayush H Kashyap**

GitHub: [@ayushhkashyap](https://github.com/ayushhkashyap)

## 📄 License

This project is developed for educational and academic purposes.
