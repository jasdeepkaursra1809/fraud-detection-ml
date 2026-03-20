from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load model + scaler
model = joblib.load("../model/fraud_model.pkl")
scaler = joblib.load("../model/scaler.pkl")


class InputData(BaseModel):
    data: list


@app.get("/")
def home():
    return {"message": "Fraud detection API running"}

@app.post("/predict")
def predict(input_data: InputData):

    try:
        data = input_data.data

        if len(data) != 30:
            return {"error": "Input must have 30 values"}

        arr = np.array(data).reshape(1, -1)

        arr = scaler.transform(arr)

        prob = model.predict_proba(arr)[0][1]

        threshold = 0.1

        if prob > threshold:
            pred = 1
        else:
            pred = 0

        return {
            "prediction": pred,
            "fraud_probability": float(prob)
        }

    except Exception as e:
        return {"error": str(e)}