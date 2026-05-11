from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# Charger modèle sauvegardé
model = joblib.load("model.pkl")

# Initialisation API
app = FastAPI()

# Création dossier logs
os.makedirs("logs", exist_ok=True)

# Fichier monitoring
LOG_FILE = "logs/current_data.csv"

# Schéma des données
class Employee(BaseModel):
    satisfaction: float
    last_evaluation: float
    projects: int
    monthly_hours: int
    tenure: int
    work_accident: int
    promoted_last_5years: int
    salary_level: int

# Route accueil
@app.get("/")
def home():
    return {"message": "API fonctionne correctement"}

# Route prédiction
@app.post("/predict")
def predict(data: Employee):

    # Convertir JSON → DataFrame
    input_data = pd.DataFrame([data.model_dump()])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Probabilité
    probability = model.predict_proba(input_data)[0][1]

    # Ajouter résultats au monitoring
    input_data["prediction"] = prediction
    input_data["probability"] = probability

    # Sauvegarde logs
    if os.path.exists(LOG_FILE):

        input_data.to_csv(
            LOG_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        input_data.to_csv(
            LOG_FILE,
            index=False
        )

    # Réponse API
    return {
        "prediction": int(prediction),
        "probability": float(probability)
    }