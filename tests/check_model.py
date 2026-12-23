
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "FinGuard-AI"

DATA_PATH = ROOT / "data" / "processed" / "banksim_day2_features.csv"
MODEL_PATH = ROOT / "models" / "finguard_day4_best_model.pkl"
THRESHOLD_PATH = ROOT / "models" / "finguard_day4_threshold.pkl"

print("Checking FinGuard AI model...")

for path in [DATA_PATH, MODEL_PATH, THRESHOLD_PATH]:
    print(path.name, ":", path.exists())
    assert path.exists(), f"Missing file: {path}"

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)

preprocessor = model.named_steps["preprocessor"]
features = list(preprocessor.feature_names_in_)

X = df[features].iloc[:5].copy()

probabilities = model.predict_proba(X)[:, 1]
predictions = (probabilities >= threshold).astype(int)

print("\nThreshold:", threshold)
print("\nSample fraud probabilities:", probabilities)
print("\nSample predictions:", predictions)

print("\nModel check successful!")
