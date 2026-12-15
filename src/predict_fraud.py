
import pandas as pd
import joblib

# Load saved model and scaler
model = joblib.load("models/random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Load one real transaction as a sample
df = pd.read_csv("data/creditcard.csv")

# Select a transaction
transaction = df.drop("Class", axis=1).iloc[[0]].copy()

# Scale Time and Amount using the saved scaler
transaction[["Time", "Amount"]] = scaler.transform(
    transaction[["Time", "Amount"]]
)

# Predict
prediction = model.predict(transaction)[0]
probability = model.predict_proba(transaction)[0][1]

print("\n========== FRAUD DETECTION RESULT ==========")

if prediction == 1:
    print("Result: FRAUDULENT TRANSACTION")
else:
    print("Result: LEGITIMATE TRANSACTION")

print(f"Fraud Probability: {probability:.4f}")
print(f"Fraud Probability (%): {probability * 100:.2f}%")

print("\nPrediction completed successfully!")
