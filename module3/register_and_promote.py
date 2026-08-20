import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

MODEL_NAME = "breast-cancer-classifier"

# --- Step A: find the best run in the experiment, programmatically ---
experiment = mlflow.get_experiment_by_name("breast-cancer-classifier")
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1 DESC"],   # sort by f1, best first
)
best_run = runs.iloc[0]
print(f"Best run: {best_run['tags.mlflow.runName']}  "
      f"f1={best_run['metrics.f1']:.3f}  "
      f"n_estimators={best_run['params.n_estimators']}")

run_id = best_run["run_id"]

# --- Step B: register that run's model as a new version ---
model_uri = f"runs:/{run_id}/model"
result = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
new_version = result.version
print(f"Registered as version {new_version}")

# --- Step C: THE GATE — mirrors your Module 2 DESIGN.md promotion rule ---
candidate_f1 = float(best_run["metrics.f1"])
candidate_recall = float(best_run["metrics.recall"])

RECALL_FLOOR = 0.90
F1_FLOOR = 0.90

if candidate_recall >= RECALL_FLOOR and candidate_f1 >= F1_FLOOR:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    print(f"GATE PASSED — version {new_version} promoted to @champion")
else:
    print(f"GATE FAILED — version {new_version} NOT promoted "
          f"(recall={candidate_recall:.3f}, f1={candidate_f1:.3f})")
