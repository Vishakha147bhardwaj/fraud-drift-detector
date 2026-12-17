import os
import anthropic
from dotenv import load_dotenv

load_dotenv()


class ClaudeFraudAnalyst:

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )
        self.model = model

    def explain_drift_alert(
        self, drift_report: dict, sample_live_texts: list[str]
    ) -> str:
        """Uses Claude to analyze KL drift metrics and write an actionable security alert."""
        prompt = f"""
You are a senior fraud risk analyst. Our production ML fraud detector just triggered a KL Divergence drift alert.

### Telemetry Metrics:
- KL Divergence Score: {drift_report['kl_score']} (Threshold exceeded)
- Legacy Model Fraud Recall on Live Batch: {drift_report['fraud_recall'] * 100:.1f}%
- Top Drifting Keywords (term, KL contribution): {drift_report['top_drifting_keywords']}

### Sample Live Transactions from Current Window:
{chr(10).join('- ' + t for t in sample_live_texts[:8])}

Provide a concise 3-part incident summary:
1. **What Changed:** Identify the shift in transaction behavior.
2. **Why the Legacy Model Failed:** Explain why recall dropped.
3. **Recommended Action:** Give one concrete next step for the ML engineering team.
"""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
