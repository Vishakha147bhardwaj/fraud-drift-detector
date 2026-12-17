# Credit Card Fraud Drift Detector

An end-to-end ML observability and concept drift monitoring system that detects shifting fraud patterns using **NLP**, **Kullback-Leibler (KL) Divergence**, and **Claude**, paired with a **FastAPI** backend and **Next.js** dashboard.

## System Architecture

```mermaid
flowchart TD
    A[Ingest Historical Transactions<br/>Kaggle Sparkov Dataset] --> B[Convert Transactions to NLP Text]
    A --> C[Train Baseline Fraud Classifier<br/>Logistic Regression]
    B --> D[(Baseline Distribution Store<br/>Reference Probabilities P)]

    E[Ingest Live Transaction Window<br/>Shifted Attack Patterns] --> F[Extract Live Word Probabilities Q<br/>with Unseen Token Tracking]
    D --> G[Compute KL Divergence<br/>D_KL P || Q]
    F --> G

    G --> H{Is Drift Above<br/>Threshold?}
    H -- No: Normal Behavior --> I[Continue Normal Scoring]
    C --> I

    H -- Yes: Drift Detected --> J[Extract Top Drifting Keywords]
    J --> K[Claude Root-Cause Explainer<br/>claude-sonnet-4-6]
    K --> L[Trigger Security Incident Report<br/>in Next.js Dashboard]
```

## How It Works

1. **Tabular-to-NLP Feature Engineering:** Converts raw credit card fields (`amt`, `category`, `merchant`, `city`, `trans_date_trans_time`) into descriptive text sequences.
2. **Baseline Modeling:** Trains a class-balanced `LogisticRegression` classifier on historical point-of-sale (`_pos`) fraud and stores the smoothed baseline vocabulary probability distribution ($P$).
3. **KL Divergence Drift Detection:** Compares incoming transaction distributions ($Q$)—including an `UNSEEN_NEW_TERMS` bucket for brand-new scam vocabulary—against $P$ using `scipy.special.kl_div`.
4. **AI Incident Analysis:** When drift exceeds the configured threshold (e.g., fraudsters shifting from physical POS skimming to online `_net` scams), **Claude** analyzes the top drifting terms and generates a plain-English incident report.

## Tech Stack

* **Machine Learning & NLP:** Python, `scikit-learn`, `scipy`, `pandas`, `numpy`
* **LLM Integration:** Anthropic SDK (`claude-sonnet-4-6`)
* **Backend API:** FastAPI, Uvicorn
* **Frontend UI:** Next.js (App Router), TypeScript, Tailwind CSS, Lucide Icons

## Local Setup

### 1. Backend (FastAPI + ML Pipeline)
```bash
# Activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt

# Configure environment variables
echo "ANTHROPIC_API_KEY=your_api_key_here" > backend/.env

# Place fraudTrain.csv and fraudTest.csv inside backend/data/ and run server
cd backend
uvicorn api:app --reload --port 8000
```

### 2. Frontend (Next.js Dashboard)
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` to adjust the KL divergence threshold, compare live transaction windows, and generate incident reports with Claude.
