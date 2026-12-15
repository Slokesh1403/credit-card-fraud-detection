
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/creditcard.csv")

print("Original dataset shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

print("After removing duplicates:", df.shape)

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset before scaling
# Stratify preserves the fraud ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale Time and Amount only
scaler = StandardScaler()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Create output directories
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save prepared datasets
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

# Save scaler for future predictions
joblib.dump(scaler, "models/scaler.pkl")

print("\nPreprocessing completed successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nTraining fraud distribution:")
print(y_train.value_counts())
print("\nTesting fraud distribution:")
print(y_test.value_counts())
