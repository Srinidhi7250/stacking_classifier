from src.data_preprocessing import load_and_preprocess_data
from src.model_training import train_models
from src.model_evaluation import evaluate_models


# Step 1: Load Data
X_train, X_test, y_train, y_test = load_and_preprocess_data()

# Step 2: Train Models
random_forest, knn, svm, stacking_model = train_models(
    X_train,
    y_train
)

# Step 3: Evaluate Models
evaluate_models(
    random_forest,
    knn,
    svm,
    stacking_model,
    X_test,
    y_test
)

print("\nProject Executed Successfully")