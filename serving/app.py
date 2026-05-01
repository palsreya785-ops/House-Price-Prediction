from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="House Price Prediction API")

# Load model safely
model_path = "models/house_model.joblib"

if not os.path.exists(model_path):
    raise Exception("Model not found! Run train.py first.")

model = joblib.load(model_path)

# Input schema
class House(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    age: int
    parking: int

@app.get("/")
def home():
    return {"message": "API is running 🚀"}

@app.post("/predict")
def predict(house: House):
    data = [[
        house.area,
        house.bedrooms,
        house.bathrooms,
        house.age,
        house.parking
    ]]

    prediction = model.predict(data)[0]

    return {
        "predicted_price": round(prediction, 2)
    }
