import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path="Final_Dataset.csv"):
    df = pd.read_csv(path)

    X = df.drop("Renewal", axis=1)
    y = df["Renewal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test
