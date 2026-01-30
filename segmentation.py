import pandas as pd
from sklearn.cluster import KMeans
import joblib

def run_segmentation(path="Final_Dataset.csv", n_clusters=4):
    df = pd.read_csv(path)

    X = df.drop("Renewal", axis=1)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df["Segment"] = kmeans.fit_predict(X)

    joblib.dump(kmeans, "customer_segmentation_model.pkl")

    return df
