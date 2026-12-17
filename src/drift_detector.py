import numpy as np
from scipy.special import kl_div
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score


class FraudDriftMonitor:

    def __init__(self, kl_threshold: float = 0.08):
        self.kl_threshold = kl_threshold
        self.vectorizer = CountVectorizer()
        self.classifier = LogisticRegression(class_weight="balanced")
        self.baseline_dist = None
        self.vocab = None

    def _transform_with_unk(self, texts):
        """Counts known words and appends a column for unseen vocabulary."""
        known_counts = self.vectorizer.transform(texts).toarray()
        known_vocab_set = set(self.vectorizer.vocabulary_.keys())
        analyzer = self.vectorizer.build_analyzer()

        unk_counts = []
        for doc in texts:
            tokens = analyzer(doc)
            unk = sum(1 for t in tokens if t not in known_vocab_set)
            unk_counts.append([unk])

        return np.hstack([known_counts, np.array(unk_counts)])

    def fit_baseline(self, df_baseline):
        """Trains the baseline ML model and stores reference distribution P."""
        # Append a dummy 'unseen_token' during fit so shapes align
        base_texts = list(df_baseline["text"])
        self.vectorizer.fit(base_texts)

        X_counts = self._transform_with_unk(base_texts)
        y = df_baseline["is_fraud"]

        self.classifier.fit(X_counts, y)

        epsilon = 1e-10
        total_words = X_counts.sum() + epsilon * X_counts.shape[1]
        self.baseline_dist = (X_counts.sum(axis=0) + epsilon) / total_words
        self.vocab = np.append(
            self.vectorizer.get_feature_names_out(), "UNSEEN_NEW_TERMS"
        )

    def evaluate_live_batch(self, df_live) -> dict:
        """Checks new transactions for KL drift and evaluates fraud recall."""
        X_live = self._transform_with_unk(list(df_live["text"]))
        y_true = df_live["is_fraud"]

        y_pred = self.classifier.predict(X_live)
        fraud_recall = recall_score(y_true, y_pred, zero_division=0)

        epsilon = 1e-10
        total_words = X_live.sum() + epsilon * X_live.shape[1]
        live_dist = (X_live.sum(axis=0) + epsilon) / total_words

        # Compute KL Divergence D_KL(P || Q)
        kl_contributions = kl_div(self.baseline_dist, live_dist)
        kl_score = float(np.sum(kl_contributions))

        top_indices = np.argsort(kl_contributions)[::-1][:5]
        drifting_keywords = [
            (str(self.vocab[idx]), round(float(kl_contributions[idx]), 4))
            for idx in top_indices
        ]

        return {
            "kl_score": round(kl_score, 4),
            "drift_detected": kl_score > self.kl_threshold,
            "fraud_recall": round(float(fraud_recall), 4),
            "top_drifting_keywords": drifting_keywords,
        }
