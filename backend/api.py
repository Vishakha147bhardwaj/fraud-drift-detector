import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.data_generator import load_real_baseline_and_drift
from src.drift_detector import FraudDriftMonitor
from src.llm_explainer import ClaudeFraudAnalyst

app = FastAPI(title="Fraud Drift Detector API")

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:3000"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_CACHE = {}

def get_cached_data(sample_size: int):
    if sample_size not in DATA_CACHE:
        train_path = (
            "data/fraudTrain.csv"
            if os.path.exists("data/fraudTrain.csv")
            else "data/sample_train.csv"
        )
        test_path = (
            "data/fraudTest.csv"
            if os.path.exists("data/fraudTest.csv")
            else "data/sample_test.csv"
        )
        # Keep sample_size within bounds of the compact sample CSVs (300 fraud rows max)
        safe_size = (
            min(sample_size, 2500) if "sample_" in train_path else sample_size
        )
        DATA_CACHE[sample_size] = load_real_baseline_and_drift(
            train_csv=train_path,
            test_csv=test_path,
            sample_size=safe_size,
        )
    return DATA_CACHE[sample_size]

class ExplainRequest(BaseModel):
    kl_threshold: float = 0.03
    sample_size: int = 4000

@app.get("/")
def health_check():
    return {"status": "ok", "service": "Fraud Drift Detector API"}

@app.get("/api/evaluate")
def evaluate_drift(kl_threshold: float = 0.03, sample_size: int = 4000):
    df_baseline, df_normal_live, df_drifted_live = get_cached_data(sample_size)

    monitor = FraudDriftMonitor(kl_threshold=kl_threshold)
    monitor.fit_baseline(df_baseline)

    normal_report = monitor.evaluate_live_batch(df_normal_live)
    drift_report = monitor.evaluate_live_batch(df_drifted_live)

    return {
        "normal_window": normal_report,
        "drifted_window": drift_report,
    }

@app.post("/api/explain")
def explain_drift(req: ExplainRequest):
    df_baseline, _, df_drifted_live = get_cached_data(req.sample_size)

    monitor = FraudDriftMonitor(kl_threshold=req.kl_threshold)
    monitor.fit_baseline(df_baseline)
    drift_report = monitor.evaluate_live_batch(df_drifted_live)

    analyst = ClaudeFraudAnalyst()
    suspicious_samples = df_drifted_live[df_drifted_live["is_fraud"] == 1][
        "text"
    ].tolist()
    explanation = analyst.explain_drift_alert(drift_report, suspicious_samples)

    return {"explanation": explanation}
