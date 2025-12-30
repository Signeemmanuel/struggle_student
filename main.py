from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

class StudentData(BaseModel):
    school: int
    sex: int
    age: int
    address: int
    famsize: int
    Pstatus: int
    Medu: int
    Fedu: int
    Mjob: int
    Fjob: int
    reason: int
    guardian: int
    traveltime: int
    studytime: int
    failures: int
    schoolsup: int
    famsup: int
    paid: int
    activities: int
    nursery: int
    higher: int
    internet: int
    romantic: int
    famrel: int
    freetime: int
    goout: int
    Dalc: int
    Walc: int
    health: int
    absences: int
   

app = FastAPI(title="Student Struggle Predictor")
model = joblib.load('student_struggle_model.pkl')

@app.get("/")
def home():
    return {"message": "Student Performance API is running"}

@app.post("/predict")
def predict_struggle(data: StudentData):
    input_df = pd.DataFrame([data.model_dump()])
    
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)
    
    result = "Struggling" if prediction[0] == 1 else "Not Struggling"
    confidence = round(float(max(probability[0]) * 100), 2)
    
    return {
        "prediction": result,
        "confidence": f"{confidence}%",
        "label_code": int(prediction[0])
    }