
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Load dataset
df = pd.read_csv("data/creditcard.csv")

sns.set_theme(style="whitegrid")

# Create output folder
import os

os.makedirs("reports", exist_ok=True)

# 1. Transaction distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Class")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("reports/class_distribution.png")
plt.show()

# 2. Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Amount"], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("reports/amount_distribution.png")
plt.show()

# 3. Amount comparison
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount")
plt.title("Transaction Amount by Class")
plt.xlabel("Transaction Class")
plt.ylabel("Amount")
plt.savefig("reports/amount_comparison.png")
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(16, 12))
correlation = df.corr()
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")
plt.show()

print("Visualization completed successfully!")
print("Charts saved inside the reports folder.")
