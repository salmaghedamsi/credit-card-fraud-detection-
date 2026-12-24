import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Meilleur run selon la PR-AUC de validation
runs = mlflow.search_runs(experiment_names=["detection-fraude"],
                          order_by=["metrics.val_pr_auc DESC"])
best = runs.iloc[0]
print("Meilleur run :", best["tags.mlflow.runName"], best["params.algorithme"])

result = mlflow.register_model(f"runs:/{best['run_id']}/model", "fraude-model")
MlflowClient().set_registered_model_alias("fraude-model", "champion", result.version)
print("Alias 'champion' -> version", result.version)