import mlflow
import mlflow.sklearn
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/fraude-model@champion")
print("Modèle chargé :", type(model).__name__)

# Test sur une fraude réelle du fichier
df = pd.read_csv("data/creditcard.csv")
fraude = df[df["Class"] == 1].drop(columns="Class").head(1)
print("Prédiction :", model.predict(fraude)[0], "| probabilité :",
      round(model.predict_proba(fraude)[0, 1], 3))