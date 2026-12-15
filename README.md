# 💳 Credit Card Fraud Detection System

A Machine Learning-based application that detects potentially fraudulent credit card transactions using Python, Scikit-learn and Streamlit.

## 🚀 Project Overview

Credit card fraud is a major challenge in digital payments. This project uses machine learning algorithms to classify transactions as legitimate or fraudulent.

It includes data preprocessing, handling imbalanced datasets, model training, evaluation and an interactive dashboard for fraud prediction.

## ✨ Key Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Feature scaling using StandardScaler
- Imbalanced data handling using SMOTE
- Logistic Regression model
- Random Forest model
- Model performance comparison
- Confusion matrix and evaluation metrics
- Fraud prediction using transaction CSV uploads
- Interactive Streamlit dashboard
- Automated testing using Pytest

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Imbalanced Data | SMOTE, imbalanced-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model Saving | Joblib |
| Testing | Pytest |

## 📊 Machine Learning Models

**1. Logistic Regression**
- Used as a baseline classification model.
- Trained using SMOTE-balanced training data.

**2. Random Forest**
- Uses multiple decision trees for classification.
- Used for the final fraud prediction application.

## 📁 Project Structure

```text
credit-card-fraud-detection/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── creditcard.csv
│   └── processed/
│
├── models/
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   └── scaler.pkl
│
├── reports/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── confusion_matrix.png
│
├── src/
│   └── src/
│
├── tests/
│   └── test_model.py
│
├── .gitignore
└── requirements.txt
```

## 📥 Dataset

Dataset: [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymized transaction features:

- Time
- V1 to V28
- Amount
- Class

**Target variable:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

Download `creditcard.csv` from Kaggle and place it inside the `data/` folder.

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
```

**2. Navigate to the project**

```bash
cd credit-card-fraud-detection
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment (Windows)**

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
python -m streamlit run dashboard/app.py
```

Make sure the dataset and trained model files are available in their required folders before running the application.

## 📈 Model Evaluation

The project evaluates models using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The confusion matrix helps identify correctly and incorrectly classified transactions.

## 🖥️ Dashboard Pages

1. **Dashboard** – Transaction statistics and overview.
2. **Fraud Prediction** – Upload transaction CSV files and predict fraud.
3. **Dataset Analysis** – Explore transaction data.
4. **Model Performance** – Evaluate the Random Forest model.
5. **Model Comparison** – Compare Logistic Regression and Random Forest.

## 🧪 Testing

Run automated tests using:

```bash
python -m pytest tests -v
```

## 🎯 Learning Outcomes

- Understanding machine learning classification.
- Working with imbalanced datasets.
- Applying SMOTE to training data.
- Training and evaluating classification models.
- Saving and loading trained models using Joblib.
- Building interactive applications using Streamlit.
- Writing basic automated tests using Pytest.

## 🔮 Future Improvements

- Real-time transaction monitoring.
- Improved fraud detection models.
- More advanced feature engineering.
- Model performance optimization.
- Deployment as a web application.

## 👨‍💻 Author

**Lokesh S**

B.E. – Electrical and Electronics Engineering

GitHub: https://github.com/Slokesh1403

LinkedIn: https://www.linkedin.com/in/slokesh4677/

---

This project is developed for educational and portfolio purposes. Predictions should not be treated as a production-grade financial fraud decision system.# credit-card-fraud-detection
# credit-card-fraud-detection
