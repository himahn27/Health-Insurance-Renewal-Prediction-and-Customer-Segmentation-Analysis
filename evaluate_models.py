import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = []

    for name, model in models.items():
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_train, y_train_pred),
            "Test Accuracy": accuracy_score(y_test, y_test_pred),
            "Train F1": f1_score(y_train, y_train_pred),
            "Test F1": f1_score(y_test, y_test_pred)
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("model_metrics.csv", index=False)

    return results_df
