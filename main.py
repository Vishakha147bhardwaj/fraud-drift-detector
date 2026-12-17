from src.data_generator import load_real_baseline_and_drift
from src.drift_detector import FraudDriftMonitor
from src.llm_explainer import ClaudeFraudAnalyst


def run_pipeline():
    print("--- 1. Loading Real Kaggle Transaction Data ---")
    df_baseline, df_normal_live, df_drifted_live = load_real_baseline_and_drift(
        train_csv="data/fraudTrain.csv",
        test_csv="data/fraudTest.csv",
        sample_size=4000,
    )

    # Note: Real-world vocabulary is much larger, so KL threshold is tuned lower (e.g., 0.03)
    monitor = FraudDriftMonitor(kl_threshold=0.03)
    monitor.fit_baseline(df_baseline)
    print(
        f"Baseline ML model trained on {len(df_baseline)} real transactions.\n"
    )

    print("--- 2. Evaluating Normal Live Window (Physical POS Fraud) ---")
    normal_report = monitor.evaluate_live_batch(df_normal_live)
    print(
        f"KL Score: {normal_report['kl_score']} | Drift Detected: {normal_report['drift_detected']} | Fraud Recall: {normal_report['fraud_recall']*100:.1f}%\n"
    )

    print(
        "--- 3. Evaluating Shifted Live Window (Online _net Fraud Shift) ---"
    )
    drift_report = monitor.evaluate_live_batch(df_drifted_live)
    print(
        f"KL Score: {drift_report['kl_score']} | Drift Detected: {drift_report['drift_detected']} | Fraud Recall: {drift_report['fraud_recall']*100:.1f}%"
    )
    print(f"Top Drifting Terms: {drift_report['top_drifting_keywords']}\n")

    if drift_report["drift_detected"]:
        print("--- 4. Requesting Incident Analysis from Claude ---")
        analyst = ClaudeFraudAnalyst()
        suspicious_samples = df_drifted_live[df_drifted_live["is_fraud"] == 1][
            "text"
        ].tolist()
        explanation = analyst.explain_drift_alert(
            drift_report, suspicious_samples
        )
        print(explanation)


if __name__ == "__main__":
    run_pipeline()
