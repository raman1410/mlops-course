import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import mlflow
import pandas as pd

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = "breast-cancer-classifier"
MODEL_ALIAS = "champion"

app = FastAPI(title="Breast Cancer Classifier API")

model = None
model_version_loaded = None


@app.on_event("startup")
def load_model():
    global model, model_version_loaded
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.pyfunc.load_model(model_uri)

    from mlflow import MlflowClient
    client = MlflowClient()
    version_info = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model_version_loaded = version_info.version
    print(f"Loaded model version {model_version_loaded} (alias={MODEL_ALIAS})")


class PredictionRequest(BaseModel):
    mean_radius: float = Field(..., alias="mean radius")
    mean_texture: float = Field(..., alias="mean texture")
    mean_perimeter: float = Field(..., alias="mean perimeter")
    mean_area: float = Field(..., alias="mean area")
    mean_smoothness: float = Field(..., alias="mean smoothness")
    mean_compactness: float = Field(..., alias="mean compactness")
    mean_concavity: float = Field(..., alias="mean concavity")
    mean_concave_points: float = Field(..., alias="mean concave points")
    mean_symmetry: float = Field(..., alias="mean symmetry")
    mean_fractal_dimension: float = Field(..., alias="mean fractal dimension")
    radius_error: float = Field(..., alias="radius error")
    texture_error: float = Field(..., alias="texture error")
    perimeter_error: float = Field(..., alias="perimeter error")
    area_error: float = Field(..., alias="area error")
    smoothness_error: float = Field(..., alias="smoothness error")
    compactness_error: float = Field(..., alias="compactness error")
    concavity_error: float = Field(..., alias="concavity error")
    concave_points_error: float = Field(..., alias="concave points error")
    symmetry_error: float = Field(..., alias="symmetry error")
    fractal_dimension_error: float = Field(..., alias="fractal dimension error")
    worst_radius: float = Field(..., alias="worst radius")
    worst_texture: float = Field(..., alias="worst texture")
    worst_perimeter: float = Field(..., alias="worst perimeter")
    worst_area: float = Field(..., alias="worst area")
    worst_smoothness: float = Field(..., alias="worst smoothness")
    worst_compactness: float = Field(..., alias="worst compactness")
    worst_concavity: float = Field(..., alias="worst concavity")
    worst_concave_points: float = Field(..., alias="worst concave points")
    worst_symmetry: float = Field(..., alias="worst symmetry")
    worst_fractal_dimension: float = Field(..., alias="worst fractal dimension")

    class Config:
        populate_by_name = True


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_version": model_version_loaded}


@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([{
        "mean radius": request.mean_radius,
        "mean texture": request.mean_texture,
        "mean perimeter": request.mean_perimeter,
        "mean area": request.mean_area,
        "mean smoothness": request.mean_smoothness,
        "mean compactness": request.mean_compactness,
        "mean concavity": request.mean_concavity,
        "mean concave points": request.mean_concave_points,
        "mean symmetry": request.mean_symmetry,
        "mean fractal dimension": request.mean_fractal_dimension,
        "radius error": request.radius_error,
        "texture error": request.texture_error,
        "perimeter error": request.perimeter_error,
        "area error": request.area_error,
        "smoothness error": request.smoothness_error,
        "compactness error": request.compactness_error,
        "concavity error": request.concavity_error,
        "concave points error": request.concave_points_error,
        "symmetry error": request.symmetry_error,
        "fractal dimension error": request.fractal_dimension_error,
        "worst radius": request.worst_radius,
        "worst texture": request.worst_texture,
        "worst perimeter": request.worst_perimeter,
        "worst area": request.worst_area,
        "worst smoothness": request.worst_smoothness,
        "worst compactness": request.worst_compactness,
        "worst concavity": request.worst_concavity,
        "worst concave points": request.worst_concave_points,
        "worst symmetry": request.worst_symmetry,
        "worst fractal dimension": request.worst_fractal_dimension,
    }])

    prediction = model.predict(row)
    return {
        "prediction": int(prediction[0]),
        "model_version": model_version_loaded,
    }
