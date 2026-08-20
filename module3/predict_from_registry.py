import mlflow
from sklearn.datasets import load_breast_cancer

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Ask the registry for whoever currently holds the "champion" alias.
# This code has NO knowledge of run IDs, n_estimators, or which experiment produced it.
model = mlflow.pyfunc.load_model("models:/breast-cancer-classifier@champion")

# Simulate an incoming prediction request
data = load_breast_cancer(as_frame=True)
sample = data.data.iloc[[0]]     # one row, like a single API request payload

prediction = model.predict(sample)
print("Prediction:", prediction)
