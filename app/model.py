import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np



app = FastAPI()

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


class PriceInput(BaseModel):
    open:float
    high:float
    low:float
    volume:float
    marketCap:float
    circulatingSupply:float


@app.get("/")
def root():
    return {"message": "Bitcoin Price Prediction API is running"}


@app.post("/predict")
def predict(data: PriceInput):
    features = np.array([[data.open, data.high, data.low, data.volume, data.marketCap, data.circulatingSupply]])

    scaled_features = scaler.transform(features)

    prediction = model.predict(scaled_features)

    return {"predicted_close": prediction[0]}