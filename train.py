import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Charger dataset
df = pd.read_csv("hr_data.csv")

# Séparer X et y
X = df.drop("churn", axis=1)
y = df["churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Définir expérience MLflow
mlflow.set_experiment("SmartPredictor")

# Start MLflow Run
with mlflow.start_run():

    # Modèle
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Entraînement
    model.fit(X_train, y_train)

    # Prédictions
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # Log paramètres
    mlflow.log_param("n_estimators", 100)

    # Log métrique
    mlflow.log_metric("accuracy", acc)

    # Log modèle MLflow
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model"
    )

    # Sauvegarde locale modèle
    joblib.dump(model, "model.pkl")

    # Log dataset pour monitoring
    mlflow.log_artifact("hr_data.csv")

    print(f"Training terminé avec accuracy : {acc}")