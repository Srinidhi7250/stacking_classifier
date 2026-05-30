from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_models(
        random_forest,
        knn,
        svm,
        stacking_model,
        X_test,
        y_test
):

    print("\nEvaluating Models...\n")

    models = {
        "Random Forest": random_forest,
        "KNN": knn,
        "SVM": svm,
        "Stacking": stacking_model
    }

    accuracy_results = {}

    for name, model in models.items():

        # Predictions
        y_pred = model.predict(X_test)

        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        accuracy_results[name] = accuracy

        print(f"{name} Accuracy: {accuracy:.4f}")

        # Classification Report
        report = classification_report(y_test, y_pred)

        print(f"\n{name} Classification Report:")
        print(report)

    # -------------------------------------------------
    # Confusion Matrix for Stacking Model
    # -------------------------------------------------

    stacking_predictions = stacking_model.predict(X_test)

    cm = confusion_matrix(y_test, stacking_predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Stacking Classifier Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # -------------------------------------------------
    # Accuracy Comparison Graph
    # -------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.bar(
        accuracy_results.keys(),
        accuracy_results.values()
    )

    plt.title("Model Accuracy Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")

    plt.savefig("outputs/accuracy_graph.png")
    plt.close()

    # -------------------------------------------------
    # Save Classification Report
    # -------------------------------------------------

    with open(
        "outputs/classification_report.txt",
        "w"
    ) as file:

        for name, model in models.items():

            y_pred = model.predict(X_test)

            file.write(f"{name}\n")
            file.write("=" * 50)
            file.write("\n")

            file.write(
                classification_report(
                    y_test,
                    y_pred
                )
            )

            file.write("\n\n")

    print("\nEvaluation Completed")
    print("Results saved in outputs folder")