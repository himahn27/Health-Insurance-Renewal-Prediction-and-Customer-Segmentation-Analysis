from load_data import load_data
from train_models import train_models
from evaluate_models import evaluate_models
from segmentation import run_segmentation
import joblib

def main():
    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Train models
    models = train_models(X_train, y_train)

    # Evaluate models
    results = evaluate_models(models, X_train, X_test, y_train, y_test)
    print(results)

    # Select best model based on Test F1
    best_model_name = results.sort_values("Test F1", ascending=False).iloc[0]["Model"]
    best_model = models[best_model_name]

    # Save best model
    joblib.dump(best_model, "best_renewal_model.pkl")

    # Run segmentation
    segmented_df = run_segmentation()
    print("Segmentation completed.")

if __name__ == "__main__":
    main()
