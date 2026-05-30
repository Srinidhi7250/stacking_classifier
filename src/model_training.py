from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import joblib

from src.stacking_classifier import build_stacking_classifier


def train_models(X_train, y_train):

    print("Training Models...\n")

    # -----------------------------
    # Individual Base Models
    # -----------------------------

    # Random Forest
    random_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    random_forest.fit(X_train, y_train)

    # KNN
    knn = KNeighborsClassifier(
        n_neighbors=5
    )

    knn.fit(X_train, y_train)

    # SVM
    svm = SVC(
        probability=True,
        random_state=42
    )

    svm.fit(X_train, y_train)

    # -----------------------------
    # Stacking Classifier
    # -----------------------------

    stacking_model = build_stacking_classifier()
    stacking_model.fit(X_train, y_train)

    # -----------------------------
    # Save Model
    # -----------------------------

    joblib.dump(
        stacking_model,
        "models/trained_stacking_model.pkl"
    )

    print("All Models Trained Successfully")

    return random_forest, knn, svm, stacking_model