
import pandas as pd
from imblearn.over_sampling import SMOTE

# Load training data only
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

print("Before SMOTE:")
print(y_train.value_counts())

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

# Save balanced training data
X_train_resampled.to_csv(
    "data/processed/X_train_balanced.csv",
    index=False
)

y_train_resampled.to_csv(
    "data/processed/y_train_balanced.csv",
    index=False
)

print("\nAfter SMOTE:")
print(y_train_resampled.value_counts())

print("\nOriginal training records:", len(X_train))
print("Balanced training records:", len(X_train_resampled))

print("\nSMOTE processing completed successfully!")
