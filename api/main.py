

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import text

from api.database import Base, engine, get_db
import api.models

from api.db_operations import (
    create_case,
    get_case,
    add_note,
    get_all_cases,
)


# 1. PROJECT PATHS

ROOT = Path(__file__).resolve().parent.parent / "FinGuard-AI"

DATA_PATH = ROOT / "data" / "processed" / "banksim_day2_features.csv"
MODEL_PATH = ROOT / "models" / "finguard_day4_best_model.pkl"
THRESHOLD_PATH = ROOT / "models" / "finguard_day4_threshold.pkl"


# 2. DATABASE TABLE INITIALIZATION

Base.metadata.create_all(bind=engine)


# 3. LOAD DATA AND MODEL

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

threshold = float(joblib.load(THRESHOLD_PATH))

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["model"]

feature_columns = list(preprocessor.feature_names_in_)

X = df[feature_columns].copy()

explainer = shap.TreeExplainer(xgb_model)


# 4. FASTAPI APPLICATION

app = FastAPI(
    title="FinGuard AI API",
    description="AI-powered fraud detection and investigation system",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 5. REQUEST SCHEMAS

class TransactionRequest(BaseModel):

    transaction_id: int = Field(ge=0)


class AnalystNoteRequest(BaseModel):

    note: str = Field(min_length=1, max_length=1000)


# 6. TRANSACTION RETRIEVAL

def get_transaction(transaction_id: int):

    if transaction_id >= len(X):

        raise HTTPException(
            status_code=404,
            detail="Transaction not found"
        )

    return X.iloc[[transaction_id]]


# 7. FRAUD PREDICTION

def predict_fraud(transaction_id: int):

    transaction = get_transaction(transaction_id)

    probability = float(
        model.predict_proba(transaction)[0][1]
    )

    prediction_value = int(probability >= threshold)

    return {
        "transaction_id": transaction_id,
        "fraud_probability": round(probability, 5),
        "fraud_probability_percent": round(probability * 100, 2),
        "decision_threshold": threshold,
        "prediction": "FRAUD" if prediction_value == 1 else "GENUINE"
    }


# 8. SHAP EXPLANATION

def explain_fraud(transaction_id: int):

    transaction = get_transaction(transaction_id)

    transformed = preprocessor.transform(transaction)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    shap_values = explainer.shap_values(transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        values = shap_values[0, :, -1]

    elif shap_values.ndim == 2:
        values = shap_values[0]

    else:
        values = shap_values

    feature_names = preprocessor.get_feature_names_out()

    if len(feature_names) != len(values):
        raise RuntimeError("SHAP feature dimensions do not match.")

    explanations = []

    for feature, value in zip(feature_names, values):

        explanations.append({
            "feature": str(feature),
            "shap_value": round(float(value), 6),
            "direction": (
                "towards_fraud" if value > 0
                else "away_from_fraud"
            )
        })

    explanations.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return explanations[:10]


# 9. HEALTH CHECK

@app.get("/health")
def health_check(db: Session = Depends(get_db)):

    database_status = "connected"

    try:
        db.execute(text("SELECT 1"))

    except Exception:
        database_status = "disconnected"

    return {
        "status": (
            "healthy" if database_status == "connected"
            else "degraded"
        ),
        "model_loaded": model is not None,
        "shap_loaded": explainer is not None,
        "dataset_rows": len(X),
        "database": database_status
    }


# 10. PREDICTION API

@app.post("/predict")
def predict_endpoint(request: TransactionRequest):

    return predict_fraud(request.transaction_id)


# 11. EXPLANATION API

@app.post("/explain")
def explain_endpoint(request: TransactionRequest):

    prediction = predict_fraud(request.transaction_id)

    explanation = explain_fraud(request.transaction_id)

    return {
        "prediction": prediction,
        "top_risk_factors": explanation,
        "explanation_note": (
            "SHAP values explain model contributions, "
            "not proof of fraud."
        )
    }


# 12. CREATE INVESTIGATION CASE

@app.post("/investigate")
def investigate_endpoint(
    request: TransactionRequest,
    db: Session = Depends(get_db)
):

    transaction_id = request.transaction_id

    prediction_result = predict_fraud(transaction_id)

    explanation_result = explain_fraud(transaction_id)

    case = create_case(
        db=db,
        transaction_id=transaction_id,
        prediction=prediction_result["prediction"],
        fraud_probability=prediction_result["fraud_probability"],
        explanation=str(explanation_result)
    )

    return {
        "message": "Investigation case saved successfully",
        "case_id": case.case_id,
        "transaction_id": case.transaction_id,
        "prediction": case.prediction,
        "fraud_probability": case.fraud_probability,
        "explanation": case.explanation,
        "created_at": case.created_at
    }


# 13. GET ALL INVESTIGATION CASES

@app.get("/cases")
def list_cases(db: Session = Depends(get_db)):

    cases = get_all_cases(db)

    return [
        {
            "case_id": case.case_id,
            "transaction_id": case.transaction_id,
            "prediction": case.prediction,
            "fraud_probability": case.fraud_probability,
            "created_at": case.created_at
        }
        for case in cases
    ]


# 14. GET SINGLE INVESTIGATION CASE

@app.get("/cases/{case_id}")
def retrieve_case(
    case_id: str,
    db: Session = Depends(get_db)
):

    case = get_case(db, case_id)

    if case is None:

        raise HTTPException(
            status_code=404,
            detail="Investigation case not found"
        )

    return {
        "case_id": case.case_id,
        "transaction_id": case.transaction_id,
        "prediction": case.prediction,
        "fraud_probability": case.fraud_probability,
        "explanation": case.explanation,
        "created_at": case.created_at,
        "notes": [
            {
                "note": note.note,
                "created_at": note.created_at
            }
            for note in case.notes
        ]
    }


# 15. ADD ANALYST NOTE

@app.post("/cases/{case_id}/notes")
def create_analyst_note(
    case_id: str,
    request: AnalystNoteRequest,
    db: Session = Depends(get_db)
):

    note = add_note(
        db=db,
        case_id=case_id,
        note_text=request.note
    )

    if note is None:

        raise HTTPException(
            status_code=404,
            detail="Investigation case not found"
        )

    return {
        "message": "Analyst note saved successfully",
        "case_id": note.case_id,
        "note": note.note,
        "created_at": note.created_at
    }


# 16. ROOT ENDPOINT

@app.get("/")
def root():

    return {
        "project": "FinGuard AI",
        "message": "Fraud Detection API is running",
        "documentation": "/docs"
    }
