import joblib
import pandas as pd

# Load trained model once
model = joblib.load("best_renewal_model.pkl")

def predict_renewal(input_data, threshold=0.4):
    """
    Predict insurance renewal for a customer
    """

    if not isinstance(input_data, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame")

    # Probability of renewal (class = 1)
    renewal_prob = model.predict_proba(input_data)[0][1]

    # Decision based on threshold
    prediction = 1 if renewal_prob >= threshold else 0

    return prediction, round(renewal_prob, 3)


# -------------------------------
# THIS PART IS THE ACTUAL RUN
# -------------------------------
if __name__ == "__main__":

    # Load dataset (demo purpose)
    df = pd.read_csv("Final_Dataset.csv")

    # Take one sample customer
    sample = df.drop("Renewal", axis=1).iloc[[0]]

    # Predict
    pred, prob = predict_renewal(sample)

    # Output
    print("Prediction:", "Renew" if pred == 1 else "Not Renew")
    print("Probability:", prob)
