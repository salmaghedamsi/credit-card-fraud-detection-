import mlflow
import mlflow.sklearn
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Données : même préparation que dans le notebook
df = pd.read_csv("data/creditcard.csv").drop_duplicates()
X = df.drop("Class", axis=1)
y = df["Class"]

# 60 % train, 20 % validation (choisir le modèle), 20 % test (évaluer)
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)


def lancer_essai(nom, algorithme, model):
    with mlflow.start_run(run_name=nom):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metriques = {
            "val_pr_auc": average_precision_score(y_val, model.predict_proba(X_val)[:, 1]),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }
        mlflow.log_param("algorithme", algorithme)
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        print(nom, algorithme, {k: round(v, 3) for k, v in metriques.items()})


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("detection-fraude")

lancer_essai("essai-1", "regression_logistique", make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)))

lancer_essai("essai-2", "random_forest", RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))

lancer_essai("essai-3", "regression_logistique_smote", make_pipeline(
    StandardScaler(),
    SMOTE(random_state=42),
    LogisticRegression(max_iter=1000, random_state=42)))