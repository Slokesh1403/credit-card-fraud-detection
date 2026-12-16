# 💳 Credit Card Fraud Detection System

**A machine learning system that detects fraudulent credit card transactions using Logistic Regression and Random Forest, with an interactive Streamlit dashboard for prediction and model evaluation.**

<!--
ADD SCREENSHOTS HERE (most important part of the README).
1. Create the folder docs/screenshots/ in your repo.
2. Save screenshots of: the dashboard, a fraud prediction result, the model evaluation page.
3. Delete this comment and uncomment the lines below.

## 📸 Demo

![Dashboard](docs/screenshots/dashboard.png)
![Prediction](docs/screenshots/prediction.png)
![Model evaluation](docs/screenshots/evaluation.png)
-->

## 🎯 Problem

Fraudulent transactions are very rare compared with genuine ones, so a model can reach high accuracy by predicting "not fraud" every time. This project handles that **class imbalance** and evaluates models with metrics that matter for fraud detection (precision, recall and F1), not accuracy alone.

## 🚀 Features

- Trains and compares **Logistic Regression** and **Random Forest** classifiers
- Uses **SMOTE** to balance the imbalanced dataset
- Evaluates models with accuracy, precision, recall, F1-score and a confusion matrix
- Interactive **Streamlit dashboard** for fraud prediction and model evaluation

## 🧠 How It Works

1. **Load** the transaction dataset.
2. **Preprocess** the data (`[describe any scaling or cleaning you did]`).
3. **Split** into training and test sets.
4. **Balance** the training data with SMOTE.
5. **Train** Logistic Regression and Random Forest models.
6. **Evaluate** both models on the test set and compare the results.
7. **Predict** on new transactions through the Streamlit dashboard.

## 📊 Dataset

`[Dataset name and source, e.g. link to the Kaggle page]`
`[Number of transactions and fraud percentage, if you know them]`

## 📈 Results

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | `[ ]`    | `[ ]`     | `[ ]`  | `[ ]`    |
| Random Forest       | `[ ]`    | `[ ]`     | `[ ]`  | `[ ]`    |

`[One sentence on which model performed better and why. Add your confusion matrix image here.]`

> Tip: for fraud detection, recall and F1 on the fraud class matter more than accuracy. Fill in these numbers from your notebook or dashboard output.

## 🛠️ Tech Stack

| Category         | Technologies                |
| ---------------- | --------------------------- |
| Language         | Python                      |
| Machine Learning | Scikit-learn                |
| Imbalanced Data  | SMOTE (imbalanced-learn)    |
| Dashboard        | Streamlit                   |
| Data Handling    | `[Pandas, NumPy, etc.]`     |

## ⚙️ Installation and Run

```bash
git clone https://github.com/Slokesh1403/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt

streamlit run [your_app_file].py
```

Replace `[your_app_file].py` with your Streamlit file name, and make sure `requirements.txt` exists in the repo.

## 🔮 Future Improvements

- Try more models, such as XGBoost
- Tune hyperparameters with cross-validation
- Deploy the dashboard online with a public demo link

## 👨‍💻 Developer

**Lokesh S** – B.E. Electrical and Electronics Engineering, building machine learning and Generative AI applications with Python.

- GitHub: [Slokesh1403](https://github.com/Slokesh1403)
- LinkedIn: [slokesh4677](https://www.linkedin.com/in/slokesh4677/)
