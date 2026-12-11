"""HireShield AI — NLP Preprocessing, TF-IDF, ML Candidate Models, and Explainable Risk Engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "was", "were", "will", "with", "you", "your",
    "we", "our", "can", "all", "any", "into", "about", "using", "role", "team",
}

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.in", "outlook.com", "hotmail.com",
    "live.com", "proton.me", "protonmail.com", "rediffmail.com", "mail.ru",
    "yandex.com", "gmx.com", "aol.com", "icloud.com", "zohomail.in",
}

SUSPICIOUS_TLDS = (".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".click", ".buzz", ".work", ".blogspot.com", ".wordpress.com")

# Categorized explainable fraud patterns (regex, label, category, severity_weight, reason)
FRAUD_SIGNAL_RULES = [
    # 1. Upfront Payment / Registration Fees
    (
        r"\b(registration\s+fee|processing\s+fee|security\s+deposit|refundable\s+deposit|training\s+fee|"
        r"onboarding\s+fee|verification\s+fee|id\s+card\s+(?:fee|processing)|kit\s+(?:fee|deposit)|"
        r"gate\s+pass\s+fee|documentation\s+fee|portal\s+(?:activation|license)\s+fee|"
        r"membership\s+fee|background\s+check\s+fee|wallet\s+recharge|initial\s+(?:deposit|recharge)|"
        r"starter\s+(?:deposit|balance|kit)|prepay\s+for|merchant\s+account|top\s*up|"
        r"stamp\s+paper\s+fee|certification\s+(?:voucher|course)\s+(?:fee|costing))\b",
        "Upfront payment or registration fee requested",
        "Upfront Payment Request",
        30,
        "Legitimate employers never ask candidates to pay registration, onboarding, training, or deposit fees.",
    ),
    (
        r"\b(pay\s+(?:rs\.?|inr|\$|usd)?\s*\d+|via\s+(?:upi|crypto|gift\s+card|paypal\s+friends)|"
        r"buy\s+(?:apple|google)?\s*gift\s*cards?|e-?check|mobile\s+deposit\s+and\s+wire|"
        r"send\s+(?:rs\.?|inr|\$)?\s*\d+)\b",
        "Suspicious payment channel or money transfer instruction",
        "Upfront Payment Request",
        26,
        "Requests for UPI transfers, gift cards, crypto deposits, or check-cashing are classic job scam indicators.",
    ),
    # 2. Sensitive Personal Information (Identity Theft)
    (
        r"\b(social\s+security\s+number|ssn\b|aadhaar|aadhar|pan\s+card|pan\s+number|passport\s+photo|"
        r"driver\s+license|bank\s+account\s+number|routing\s+number|debit\s+card|cvv\b|upi\s+pin|"
        r"otp\s+verification|net\s+banking|banking\s+login|mother\s+maiden\s+name|credit\s+score\s+report|"
        r"bank\s+passbook)\b",
        "Early request for sensitive personal or banking credentials",
        "Sensitive Personal Info",
        28,
        "Asking for Aadhaar, PAN, SSN, bank/card numbers, or OTPs before formal HR onboarding risks identity theft.",
    ),
    # 3. Fake Recruiter / Informal Messaging-Only Hiring
    (
        r"\b(whatsapp\s+(?:only|chat|number|interview|confirmation)|telegram\s+(?:only|chat|group|desk|interview)|"
        r"message\s+@[a-z0-9_]+|direct\s+offer\s+letter|no\s+(?:technical\s+)?interview|"
        r"without\s+(?:coding\s+)?interview|no\s+(?:written\s+)?test|instant\s+(?:selection|approval|offer)|"
        r"direct\s+selection|guaranteed\s+(?:placement|acceptance|job\s+offer)|selected\s+directly)\b",
        "Bypassed hiring process or informal messaging-only recruitment",
        "Unverified Recruiter Process",
        22,
        "Real companies conduct structured evaluations and do not issue instant offers solely over WhatsApp or Telegram.",
    ),
    # 4. Unrealistic Salary & Zero-Skill / Task Scam Claims
    (
        r"\b(no\s+(?:prior\s+)?experience\s+(?:needed|required)|zero\s+(?:coding|experience|skills)|"
        r"no\s+skills\s+required|no\s+resume|copy\s*paste\s+work|form\s+filling\s+job|"
        r"liking\s+youtube\s+videos|rating\s+hotel\s+reviews|app\s+optimization\s+clicks|"
        r"boosting\s+product\s+ratings|guaranteed\s+(?:weekly|monthly|daily)\s+(?:income|payout|salary)|"
        r"unlimited\s+income|passive\s+salary|work\s+from\s+mobile\s+\d+\s*(?:hour|hr|minute))\b",
        "Unrealistic income promise or task-scam pattern",
        "Unrealistic Claim / Task Scam",
        22,
        "High pay promised for trivial tasks (copy-paste, liking videos, rating apps) with zero skills is a major fraud signal.",
    ),
    # 5. High-Pressure Urgency Tactics
    (
        r"\b(pay\s+before\s+\d+\s*(?:pm|am)|within\s+\d+\s+hours?\s+or\s+offer|only\s+\d+\s+(?:slots|seats)\s+left|"
        r"hurry|immediate\s+start\s+today|apply\s+immediately\s+via|offer\s+will\s+be\s+cancelled)\b",
        "Artificial urgency or pressure to act immediately",
        "Pressure Tactics",
        12,
        "Scammers create artificial time pressure so students act quickly without verifying the company.",
    ),
]


def clean_text(text: str) -> str:
    """Normalize text for NLP preprocessing while preserving key numeric/domain cues."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+", " url_token ", text)
    text = re.sub(r"\S+@\S+", " email_token ", text)
    text = re.sub(r"(?:rs\.?|inr)\s*\d[\d,]*|\d[\d,]*\s*(?:rs\.?|inr)\b", " inr_amount ", text)
    text = re.sub(r"\$\s*\d[\d,]*", " usd_amount ", text)
    text = re.sub(r"[^a-z0-9\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_negated_match(text: str, start_idx: int) -> bool:
    """Return True if a matched phrase is preceded by a clear negation disclaimer."""
    prefix = text[max(0, start_idx - 48) : start_idx].lower()
    return bool(
        re.search(
            r"\b(?:never|no|not|zero|without|neither|nor|free\s+of|does\s+not|doesn't|do\s+not|won't|will\s+not)\b(?:\s+\w+){0,5}\s*$",
            prefix,
        )
    )


def tokenize(text: str) -> List[str]:
    """Generate filtered unigrams and informative bigrams."""
    cleaned = clean_text(text)
    tokens = [t for t in cleaned.split() if len(t) > 1 and t not in STOPWORDS]
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class CustomTfidfVectorizer:
    """Pure-NumPy TF-IDF vectorizer supporting unigrams and bigrams."""

    def __init__(self, max_features: int = 1200, min_df: int = 2):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.feature_names: List[str] = []

    def fit(self, documents: List[str]) -> "CustomTfidfVectorizer":
        n_docs = len(documents)
        df_counter: Counter = Counter()
        for doc in documents:
            df_counter.update(set(tokenize(doc)))

        eligible = [(term, count) for term, count in df_counter.items() if count >= self.min_df]
        eligible.sort(key=lambda x: (-x[1], x[0]))
        selected = eligible[: self.max_features]

        self.feature_names = [term for term, _ in selected]
        self.vocab = {term: idx for idx, term in enumerate(self.feature_names)}
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counter[term])) + 1.0 for term in self.feature_names],
            dtype=np.float64,
        )
        return self

    def transform(self, documents: List[str]) -> np.ndarray:
        mat = np.zeros((len(documents), len(self.vocab)), dtype=np.float64)
        for row_idx, doc in enumerate(documents):
            counts = Counter(tokenize(doc))
            for term, tf in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(tf)) * self.idf[col_idx]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat


def extract_engineered_features(record: Dict[str, str]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract structured recruiter, domain, salary, and keyword features."""
    title = (record.get("job_title") or "").strip()
    company = (record.get("company_name") or "").strip()
    email = (record.get("recruiter_email") or "").strip().lower()
    website = (record.get("company_website") or "").strip().lower()
    salary = (record.get("salary_offered") or "").strip().lower()
    desc = (record.get("job_description") or "").strip()
    combined = f"{title} {company} {salary} {desc}".lower()

    # 1. Recruiter email & domain verification
    email_domain = email.split("@")[-1] if "@" in email else ""
    is_free_email = 1.0 if email_domain in FREE_EMAIL_DOMAINS else 0.0
    is_suspicious_tld = 1.0 if any(email_domain.endswith(tld) or tld in website for tld in SUSPICIOUS_TLDS) else 0.0
    missing_website = 1.0 if not website else 0.0

    # Domain mismatch heuristic: company tokens vs corporate domain
    company_tokens = [w for w in re.findall(r"[a-z0-9]+", company.lower()) if len(w) > 2 and w not in {"inc", "ltd", "llc", "corp", "global", "india", "solutions", "technologies", "labs", "services"}]
    domain_matches_company = 0.0
    if email_domain and not is_free_email and company_tokens:
        if any(tok[:4] in email_domain for tok in company_tokens):
            domain_matches_company = 1.0
    if website and company_tokens:
        if any(tok[:4] in website for tok in company_tokens):
            domain_matches_company = 1.0

    # 2. Salary realism check
    salary_unrealistic = 0.0
    salary_text = f"{salary} {desc.lower()}"
    hourly_match = re.findall(r"\$\s*(\d+(?:\.\d+)?)\s*(?:/|\s*per\s*)?(?:hr|hour)", salary_text)
    if hourly_match and max(float(x) for x in hourly_match) >= 55:
        salary_unrealistic = 1.0
    inr_monthly = re.findall(r"(?:rs\.?|inr)?\s*(\d{2,3})[,\s]?(\d{3})\s*(?:/|\s*per\s*)?(?:month|pm|monthly)?", salary_text)
    for prefix, suffix in inr_monthly:
        val = int(prefix + suffix)
        if ("intern" in combined or "fresher" in combined or "data entry" in combined or "copy paste" in combined) and val >= 45000 and is_free_email:
            salary_unrealistic = 1.0
        elif val >= 75000 and ("data entry" in combined or "copy paste" in combined or "form filling" in combined or "typing" in combined):
            salary_unrealistic = 1.0
    daily_inr = re.findall(r"(?:rs\.?|inr)\s*(\d[\d,]*)\s*(?:/|\s*per\s*)?(?:day|daily)", salary_text)
    if daily_inr:
        for raw in daily_inr:
            if int(raw.replace(",", "")) >= 2500:
                salary_unrealistic = 1.0

    # 3. Rule hits (negation-aware for fee disclaimers)
    fee_matches = [
        m
        for pat in (FRAUD_SIGNAL_RULES[0][0], FRAUD_SIGNAL_RULES[1][0])
        for m in re.finditer(pat, combined)
        if not is_negated_match(combined, m.start())
    ]
    fee_hits = 1.0 if fee_matches else 0.0
    pii_hits = 1.0 if re.search(FRAUD_SIGNAL_RULES[2][0], combined) else 0.0
    messaging_hits = 1.0 if re.search(FRAUD_SIGNAL_RULES[3][0], combined) else 0.0
    task_scam_hits = 1.0 if re.search(FRAUD_SIGNAL_RULES[4][0], combined) else 0.0
    urgency_hits = 1.0 if re.search(FRAUD_SIGNAL_RULES[5][0], combined) else 0.0

    # Positive legitimacy signals (structured process, official portal, technical stack)
    legit_process_hits = 1.0 if re.search(
        r"\b(technical\s+(?:interview|round)|coding\s+(?:assessment|round|test)|github|portfolio|"
        r"never\s+charges?\s+any\s+fee|no\s+(?:application\s+)?fee|official\s+careers|panel\s+interview|"
        r"sprint\s+planning|code\s+review|unit\s+tests)\b",
        combined,
    ) else 0.0

    vec = np.array(
        [
            is_free_email,
            is_suspicious_tld,
            missing_website,
            1.0 - domain_matches_company,
            salary_unrealistic,
            fee_hits,
            pii_hits,
            messaging_hits,
            task_scam_hits,
            urgency_hits,
            legit_process_hits,
        ],
        dtype=np.float64,
    )
    meta = {
        "email_domain": email_domain,
        "is_free_email": bool(is_free_email),
        "is_suspicious_tld": bool(is_suspicious_tld),
        "missing_website": bool(missing_website),
        "domain_matches_company": bool(domain_matches_company),
        "salary_unrealistic": bool(salary_unrealistic),
        "fee_hits": bool(fee_hits),
        "pii_hits": bool(pii_hits),
        "messaging_hits": bool(messaging_hits),
        "task_scam_hits": bool(task_scam_hits),
        "urgency_hits": bool(urgency_hits),
        "legit_process_hits": bool(legit_process_hits),
    }
    return vec, meta


class LogisticRegressionNumPy:
    """L2-regularized Logistic Regression classifier implemented in NumPy."""

    def __init__(self, lr: float = 0.8, reg: float = 0.015, epochs: int = 700):
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.weights: np.ndarray = np.array([])
        self.bias: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNumPy":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0

        for _ in range(self.epochs):
            linear = X @ self.weights + self.bias
            preds = self._sigmoid(linear)
            err = preds - y
            dw = (X.T @ err) / n_samples + self.reg * self.weights
            db = float(np.mean(err))
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


class _DecisionNode:
    """Internal or leaf node for a CART Gini decision tree."""

    def __init__(
        self,
        feature_idx: int | None = None,
        threshold: float | None = None,
        left: "_DecisionNode | None" = None,
        right: "_DecisionNode | None" = None,
        prob: float | None = None,
    ):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.prob = prob


class RandomForestNumPy:
    """Bagged ensemble of Gini Decision Trees with random feature subsampling."""

    def __init__(self, n_estimators: int = 25, max_depth: int = 5, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.trees: List[_DecisionNode] = []

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        p = float(np.mean(y))
        return 2.0 * p * (1.0 - p)

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator) -> _DecisionNode:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples < 4 or len(np.unique(y)) == 1:
            return _DecisionNode(prob=float(np.mean(y)))

        m_try = max(4, int(math.sqrt(n_features)))
        feat_indices = rng.choice(n_features, size=min(m_try, n_features), replace=False)

        best_gain = 0.0
        best_feat = None
        best_thresh = None
        parent_gini = self._gini(y)

        for f_idx in feat_indices:
            col = X[:, f_idx]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue
            candidates = unique_vals if len(unique_vals) <= 6 else np.quantile(col, [0.25, 0.5, 0.75])
            for thresh in candidates:
                left_mask = col <= thresh
                right_mask = ~left_mask
                if np.sum(left_mask) < 2 or np.sum(right_mask) < 2:
                    continue
                gain = parent_gini - (
                    (np.sum(left_mask) / n_samples) * self._gini(y[left_mask])
                    + (np.sum(right_mask) / n_samples) * self._gini(y[right_mask])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f_idx)
                    best_thresh = float(thresh)

        if best_feat is None or best_thresh is None:
            return _DecisionNode(prob=float(np.mean(y)))

        left_mask = X[:, best_feat] <= best_thresh
        return _DecisionNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build_tree(X[left_mask], y[left_mask], depth + 1, rng),
            right=self._build_tree(X[~left_mask], y[~left_mask], depth + 1, rng),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestNumPy":
        rng = np.random.default_rng(self.seed)
        n_samples = X.shape[0]
        self.trees = []
        for _ in range(self.n_estimators):
            sample_idx = rng.integers(0, n_samples, size=n_samples)
            self.trees.append(self._build_tree(X[sample_idx], y[sample_idx], 0, rng))
        return self

    def _predict_one(self, node: _DecisionNode, row: np.ndarray) -> float:
        while node.prob is None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prob

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0], dtype=np.float64)
        for tree in self.trees:
            preds += np.array([self._predict_one(tree, row) for row in X])
        return preds / max(1, len(self.trees))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute Precision, Recall, F1-score, Accuracy, and Confusion Matrix."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)

    return {
        "accuracy": round(accuracy * 100, 1),
        "precision": round(precision * 100, 1),
        "recall": round(recall * 100, 1),
        "f1_score": round(f1 * 100, 1),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


class HireShieldAnalyzer:
    """End-to-end HireShield AI pipeline: Preprocess -> TF-IDF -> Train/Select -> Explainable Risk Report."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.vectorizer = CustomTfidfVectorizer(max_features=900, min_df=2)
        self.lr_model = LogisticRegressionNumPy(lr=0.85, reg=0.01, epochs=750)
        self.rf_model = RandomForestNumPy(n_estimators=25, max_depth=5, seed=42)
        self.selected_model_name = "Logistic Regression"
        self.metrics_summary: Dict[str, Any] = {}
        self.top_fraud_terms: List[Dict[str, Any]] = []
        self.top_legit_terms: List[Dict[str, Any]] = []
        self._train_and_evaluate()

    def _build_feature_matrix(self, records: List[Dict[str, str]], fit_vectorizer: bool = False) -> np.ndarray:
        texts = [
            f"{r.get('job_title', '')} {r.get('company_name', '')} {r.get('salary_offered', '')} {r.get('job_description', '')}"
            for r in records
        ]
        if fit_vectorizer:
            X_tfidf = self.vectorizer.fit(texts).transform(texts)
        else:
            X_tfidf = self.vectorizer.transform(texts)

        eng_rows = [extract_engineered_features(r)[0] for r in records]
        X_eng = np.vstack(eng_rows)
        # Scale engineered features smoothly relative to L2-normalized TF-IDF
        return np.hstack([X_tfidf, X_eng * 0.45])

    def _train_and_evaluate(self) -> None:
        records = self.df.to_dict(orient="records")
        y = self.df["label"].astype(int).to_numpy()

        # Stratified 80/20 split
        rng = np.random.default_rng(42)
        fraud_idx = np.where(y == 1)[0]
        legit_idx = np.where(y == 0)[0]
        rng.shuffle(fraud_idx)
        rng.shuffle(legit_idx)

        n_test_f = max(2, int(len(fraud_idx) * 0.2))
        n_test_l = max(2, int(len(legit_idx) * 0.2))
        test_idx = np.concatenate([fraud_idx[:n_test_f], legit_idx[:n_test_l]])
        train_idx = np.concatenate([fraud_idx[n_test_f:], legit_idx[n_test_l:]])

        train_records = [records[i] for i in train_idx]
        test_records = [records[i] for i in test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        X_train = self._build_feature_matrix(train_records, fit_vectorizer=True)
        X_test = self._build_feature_matrix(test_records, fit_vectorizer=False)

        self.lr_model.fit(X_train, y_train)
        self.rf_model.fit(X_train, y_train)

        lr_metrics = compute_classification_metrics(y_test, self.lr_model.predict(X_test))
        rf_metrics = compute_classification_metrics(y_test, self.rf_model.predict(X_test))

        # Select best candidate by F1-score (tie-break to Logistic Regression for smooth calibration)
        if rf_metrics["f1_score"] > lr_metrics["f1_score"]:
            self.selected_model_name = "Random Forest"
        else:
            self.selected_model_name = "Logistic Regression"

        # Re-fit on full dataset for strongest demo inference while preserving honest held-out metrics
        X_full = self._build_feature_matrix(records, fit_vectorizer=True)
        self.lr_model.fit(X_full, y)
        self.rf_model.fit(X_full, y)

        # Extract top interpretable TF-IDF weights from Logistic Regression
        n_tfidf = len(self.vectorizer.feature_names)
        tfidf_weights = self.lr_model.weights[:n_tfidf]
        sorted_idx = np.argsort(tfidf_weights)

        self.top_fraud_terms = [
            {"term": self.vectorizer.feature_names[i].replace("_", " "), "weight": round(float(tfidf_weights[i]), 3)}
            for i in sorted_idx[-10:][::-1]
        ]
        self.top_legit_terms = [
            {"term": self.vectorizer.feature_names[i].replace("_", " "), "weight": round(float(abs(tfidf_weights[i])), 3)}
            for i in sorted_idx[:10]
        ]

        self.metrics_summary = {
            "dataset_total": len(records),
            "fraud_count": int(np.sum(y == 1)),
            "legit_count": int(np.sum(y == 0)),
            "train_size": len(train_records),
            "test_size": len(test_records),
            "tfidf_vocab_size": n_tfidf,
            "selected_model": self.selected_model_name,
            "candidates": {
                "Logistic Regression": lr_metrics,
                "Random Forest": rf_metrics,
            },
            "top_fraud_terms": self.top_fraud_terms,
            "top_legit_terms": self.top_legit_terms,
        }

    def analyze(self, payload: Dict[str, str]) -> Dict[str, Any]:
        """Run the 7-stage HireShield AI analysis pipeline on a job posting."""
        job_title = (payload.get("job_title") or "Untitled Role").strip()
        company_name = (payload.get("company_name") or "Unspecified Company").strip()
        recruiter_email = (payload.get("recruiter_email") or "").strip()
        company_website = (payload.get("company_website") or "").strip()
        salary_offered = (payload.get("salary_offered") or "").strip()
        job_description = (payload.get("job_description") or "").strip()

        # Stage 2 & 3: Preprocessing & Feature Extraction
        cleaned = clean_text(job_description)
        tokens = tokenize(job_description)
        X_vec = self._build_feature_matrix([payload], fit_vectorizer=False)
        _, meta = extract_engineered_features(payload)

        # Stage 4: Model Analysis (both candidates evaluated; selected model leads)
        lr_prob = float(self.lr_model.predict_proba(X_vec)[0])
        rf_prob = float(self.rf_model.predict_proba(X_vec)[0])
        ml_prob = (0.65 * lr_prob + 0.35 * rf_prob) if self.selected_model_name == "Logistic Regression" else (0.35 * lr_prob + 0.65 * rf_prob)

        # Stage 5: Explainable Risk Scoring & Signal Detection
        warning_signals: List[Dict[str, Any]] = []
        highlighted_spans: List[Dict[str, str]] = []
        combined_text = f"{job_title}. {job_description}"

        for pattern, label, category, weight, detail in FRAUD_SIGNAL_RULES:
            raw_matches = list(re.finditer(pattern, combined_text, flags=re.IGNORECASE))
            if category == "Upfront Payment Request":
                matches = [m for m in raw_matches if not is_negated_match(combined_text, m.start())]
            else:
                matches = raw_matches
            if matches:
                matched_phrases = sorted({m.group(0).strip() for m in matches})
                warning_signals.append(
                    {
                        "title": label,
                        "category": category,
                        "severity": "high" if weight >= 22 else "medium",
                        "impact": weight,
                        "detail": detail,
                        "evidence": matched_phrases[:4],
                    }
                )
                for m in matches:
                    highlighted_spans.append(
                        {
                            "phrase": m.group(0),
                            "category": category,
                            "reason": label,
                        }
                    )

        # Recruiter domain warnings
        recruiter_risk_score = 0
        if not recruiter_email:
            recruiter_risk_score += 18
            warning_signals.append(
                {
                    "title": "Missing recruiter email address",
                    "category": "Recruiter Verification",
                    "severity": "medium",
                    "impact": 12,
                    "detail": "No official recruiter email was provided to verify sender authenticity.",
                    "evidence": ["No email supplied"],
                }
            )
        elif meta["is_free_email"]:
            recruiter_risk_score += 55
            warning_signals.append(
                {
                    "title": f"Unverified free email domain (@{meta['email_domain']})",
                    "category": "Recruiter Verification",
                    "severity": "high",
                    "impact": 20,
                    "detail": f"Recruiter uses a free webmail address (@{meta['email_domain']}) instead of an official corporate domain.",
                    "evidence": [recruiter_email],
                }
            )
        elif meta["is_suspicious_tld"]:
            recruiter_risk_score += 70
            warning_signals.append(
                {
                    "title": "Suspicious or disposable domain extension",
                    "category": "Recruiter Verification",
                    "severity": "high",
                    "impact": 24,
                    "detail": "The recruiter email or website uses a high-risk domain extension frequently abused in phishing.",
                    "evidence": [meta["email_domain"] or company_website],
                }
            )
        elif not meta["domain_matches_company"] and company_name != "Unspecified Company":
            recruiter_risk_score += 30
            warning_signals.append(
                {
                    "title": "Company name and domain mismatch",
                    "category": "Recruiter Verification",
                    "severity": "medium",
                    "impact": 14,
                    "detail": f"Domain '{meta['email_domain']}' does not clearly match '{company_name}'. Verify via official careers page.",
                    "evidence": [meta["email_domain"]],
                }
            )

        if meta["missing_website"]:
            recruiter_risk_score += 20
            warning_signals.append(
                {
                    "title": "No official company career URL provided",
                    "category": "Recruiter Verification",
                    "severity": "low",
                    "impact": 8,
                    "detail": "Legitimate postings normally link back to an official company careers portal.",
                    "evidence": ["Missing website"],
                }
            )
        recruiter_risk_score = min(100, recruiter_risk_score)

        # Salary realism score
        salary_risk_score = 0
        if meta["salary_unrealistic"]:
            salary_risk_score = 88
            warning_signals.append(
                {
                    "title": "Unrealistic salary or stipend promise",
                    "category": "Salary Realism",
                    "severity": "high",
                    "impact": 22,
                    "detail": f"Offered compensation ('{salary_offered or 'listed in text'}') is unusually high for the role requirements.",
                    "evidence": [salary_offered or "High compensation claim"],
                }
            )
        elif not salary_offered:
            salary_risk_score = 22

        # Keyword & rule score
        rule_impact_sum = sum(s["impact"] for s in warning_signals if s["category"] not in {"Recruiter Verification", "Salary Realism"})
        keyword_risk_score = min(100, rule_impact_sum)

        # Blend ML probability + domain/salary/rule signals into calibrated 0-100 risk score
        ml_score = ml_prob * 100.0
        blended = (
            0.46 * ml_score
            + 0.24 * keyword_risk_score
            + 0.18 * recruiter_risk_score
            + 0.12 * salary_risk_score
        )
        if meta["fee_hits"] or meta["pii_hits"]:
            blended = max(blended, 74.0)
        if meta["legit_process_hits"] and not meta["fee_hits"] and not meta["pii_hits"] and not meta["is_free_email"]:
            blended = min(blended, 32.0)

        risk_score = int(round(max(2.0, min(98.0, blended))))

        if risk_score >= 65:
            risk_category = "HIGH RISK"
        elif risk_score >= 35:
            risk_category = "MEDIUM RISK"
        else:
            risk_category = "LOW RISK"

        # Top contributing TF-IDF tokens present in this posting
        n_tfidf = len(self.vectorizer.feature_names)
        tfidf_weights = self.lr_model.weights[:n_tfidf]
        doc_vec = X_vec[0, :n_tfidf]
        contributions = doc_vec * tfidf_weights
        top_pos_idx = np.argsort(contributions)[-6:][::-1]
        nlp_evidence = [
            {
                "term": self.vectorizer.feature_names[i].replace("_", " "),
                "contribution": round(float(contributions[i]), 3),
            }
            for i in top_pos_idx
            if contributions[i] > 0.01
        ]

        # Stage 6: Human-Readable Explainable AI Summary
        if warning_signals:
            top_reasons = [s["title"].lower() for s in sorted(warning_signals, key=lambda x: -x["impact"])[:3]]
            reason_str = ", ".join(top_reasons[:-1]) + (f" and {top_reasons[-1]}" if len(top_reasons) > 1 else top_reasons[0])
        else:
            reason_str = "standard hiring terminology and verified recruiter signals"

        if risk_category == "HIGH RISK":
            explanation = (
                f"This job posting has been flagged as potentially fraudulent ({risk_score}/100) because it exhibits "
                f"{reason_str}. Avoid sending money, personal identity documents, or banking details."
            )
            recommendation = [
                "Do NOT pay any registration, security, training, or kit fee.",
                "Do NOT share Aadhaar, PAN, SSN, bank account details, or OTPs.",
                "Verify this role independently on the company's official careers domain.",
                "Report the posting if contacted solely via WhatsApp or Telegram.",
            ]
        elif risk_category == "MEDIUM RISK":
            explanation = (
                f"This posting shows moderate warning signs ({risk_score}/100), including {reason_str}. "
                f"Proceed with caution and independently verify the recruiter before sharing personal details."
            )
            recommendation = [
                "Confirm the recruiter's identity via LinkedIn and official company email.",
                "Request a formal video interview before submitting any documents.",
                "Verify the company domain registration and physical office address.",
            ]
        else:
            explanation = (
                f"This job posting appears low risk ({risk_score}/100) with {reason_str}. "
                f"The ML classifier and rule engine found no major scam indicators, though standard caution always applies."
            )
            recommendation = [
                "Apply directly through the company's official career portal when possible.",
                "Keep a copy of the job description and interview schedule.",
                "Never pay fees at any stage — legitimate employers cover onboarding costs.",
            ]

        # Stage 7: 7-stage Pipeline Trace (matches Slide 4)
        pipeline_trace = [
            {"stage": 1, "name": "User Input", "detail": f"Ingested '{job_title}' at {company_name}"},
            {"stage": 2, "name": "Preprocessing", "detail": f"Cleaned text into {len(cleaned.split())} normalized words"},
            {"stage": 3, "name": "Feature Extraction", "detail": f"Generated {len(tokens)} unigrams/bigrams & 11 metadata signals"},
            {"stage": 4, "name": "Model Analysis", "detail": f"{self.selected_model_name} fraud probability: {ml_prob * 100:.1f}%"},
            {"stage": 5, "name": "Risk Scoring", "detail": f"Blended score: {risk_score}/100 ({risk_category})"},
            {"stage": 6, "name": "Explanation", "detail": f"Identified {len(warning_signals)} explainable warning signals"},
            {"stage": 7, "name": "Final Report", "detail": "Generated actionable safety verdict & keyword highlights"},
        ]

        return {
            "job_title": job_title,
            "company_name": company_name,
            "recruiter_email": recruiter_email,
            "company_website": company_website,
            "salary_offered": salary_offered,
            "job_description": job_description,
            "risk_score": risk_score,
            "risk_category": risk_category,
            "ml_probability": round(ml_prob * 100, 1),
            "candidate_probabilities": {
                "logistic_regression": round(lr_prob * 100, 1),
                "random_forest": round(rf_prob * 100, 1),
            },
            "signal_breakdown": {
                "nlp_model": round(ml_score, 1),
                "keyword_signals": round(keyword_risk_score, 1),
                "recruiter_trust": round(recruiter_risk_score, 1),
                "salary_realism": round(salary_risk_score, 1),
            },
            "warning_signals": warning_signals,
            "highlighted_spans": highlighted_spans,
            "nlp_evidence": nlp_evidence,
            "explanation": explanation,
            "recommendation": recommendation,
            "pipeline_trace": pipeline_trace,
        }
