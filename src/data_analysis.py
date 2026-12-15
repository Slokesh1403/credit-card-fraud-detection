
import pandas as pd

# Load the credit card dataset
DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

# Display first five records
print("\nFirst 5 Transactions:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Fraud distribution
print("\nTransaction Class Distribution:")
print(df["Class"].value_counts())

# Fraud percentages
print("\nTransaction Class Percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

# Transaction amount statistics
print("\nTransaction Amount Statistics:")
print(df["Amount"].describe())

print("\n========== ANALYSIS COMPLETED ==========")
