import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def load_and_preprocess_data():

    # Load dataset
    df = pd.read_csv("data/Churn_Modelling.csv")

    print("Dataset Loaded Successfully")
    print(df.head())

    # Remove unnecessary columns
    df.drop(columns=["RowNumber", "CustomerId", "Surname"], inplace=True)

    # Encode categorical variables
    label_encoder_gender = LabelEncoder()
    df["Gender"] = label_encoder_gender.fit_transform(df["Gender"])

    # One-hot encoding for Geography
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)

    # Features and target
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save scaler and encoder
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(label_encoder_gender, "models/label_encoder.pkl")

    print("Preprocessing Completed")

    return X_train, X_test, y_train, y_test