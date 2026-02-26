from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI()

# Define input format
class InputData(BaseModel):
    data: list[float]

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict")
def predict(input_data: InputData):
    prediction = model.predict([input_data.data])
    return {"prediction": int(prediction[0])}