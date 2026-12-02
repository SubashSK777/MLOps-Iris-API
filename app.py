import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Iris ML Inference Service")

model = joblib.load("model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


class IrisFeatures(BaseModel):
    features: list[float] = Field(..., min_length=4, max_length=4)


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict")
def predict(payload: IrisFeatures):
    prediction = model.predict([payload.features])[0]
    probabilities = model.predict_proba([payload.features])[0]
    return {
        "predicted_class_id": int(prediction),
        "predicted_species": CLASS_NAMES[int(prediction)],
        "confidence": round(float(max(probabilities)), 4),
    }