# FinGuard AI – Explainable Financial Fraud Detection System

An end-to-end financial fraud detection and investigation prototype built using Machine Learning, XGBoost and explainable AI.

## Project Overview

FinGuard AI identifies potentially fraudulent financial transactions using an XGBoost classification model trained on the BankSim synthetic transaction dataset.

The project explores fraud detection under class imbalance, decision-threshold optimisation, model explainability and backend integration.

## Model Performance

**Improved XGBoost candidate – held-out test results**

| Metric | Result |
|---|---:|
| Accuracy | 98.59% |
| Precision | 45.45% |
| Recall | 83.68% |
| F1-score | 58.91% |
| ROC-AUC | 99.27% |
| PR-AUC | 79.93% |

Decision threshold: 0.8625

These results are from a synthetic dataset and should not be interpreted as real-world banking performance.

## Key Features

- Financial transaction preprocessing and feature engineering.
- XGBoost-based fraud classification.
- Class-imbalance handling.
- Decision-threshold optimisation.
- SHAP-based model explainability.
- FastAPI prediction and explanation endpoints.
- PostgreSQL investigation case management.
- MLflow experiment tracking.
- Evidently AI monitoring experiments.
- LangGraph-based AI investigation agent prototype.

## Technology Stack

- **Language:** Python
- **Machine Learning:** XGBoost, Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Explainable AI:** SHAP
- **Backend:** FastAPI
- **Database:** PostgreSQL, SQLAlchemy
- **Experiment Tracking:** MLflow
- **Monitoring:** Evidently AI
- **AI Agent:** LangGraph, Ollama

## Project Structure

```text
FinGuard-AI/
├── api/
├── dashboard/
├── tests/
├── FinGuard-AI/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   └── outputs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Running the API

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your PostgreSQL connection in a local `.env` file.

Start the API:

```bash
python -m uvicorn api.main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## Dataset

This project uses the BankSim synthetic financial transaction dataset.

The dataset is synthetic and does not contain actual customer banking transactions.

## Disclaimer

FinGuard AI is an educational and portfolio project. It is not a production banking fraud detection system and has not been validated on real-world banking transactions.

## Author

Rahul Raj S

B.Tech – Electronics and Communication Engineering

GitHub: https://github.com/rahulraj270907-sketch