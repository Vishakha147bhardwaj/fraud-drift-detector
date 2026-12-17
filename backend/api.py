from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.data_generator import load_real_baseline_and_drift
from src.drift_detector import FraudDriftMonitor
from src.llm_explainer import ClaudeFraudAnalyst

app = FastAPI(title="Fraud Drift Detector API")

# Allow Next.js (localhost:3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache datasets on startup so UI slider updates are instant
DATA_CACHE = {}


def get_cached_data(sample_size: int):
    if sample_size not in DATA_CACHE:
        DATA_CACHE[sample_size] = load_real_baseline_and_drift(
            train_csv="data/fraudTrain.csv",
            test_csv="data/fraudTest.csv",
            sample_size=sample_size,
        )
    return DATA_CACHE[sample_size]


class ExplainRequest(BaseModel):
    kl_threshold: float = 0.03
    sample_size: int = 4000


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
