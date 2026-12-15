
import joblib
import pandas as pd
import os

def test_model_prediction():

    model = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")

    df = pd.read_csv("data/creditcard.csv")

    sample = df.drop(columns=["Class"]).iloc[[0]].copy()

    sample[["Time", "Amount"]] = scaler.transform(
        sample[["Time", "Amount"]]
    )

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]
