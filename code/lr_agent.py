"""
lr_agent.py
Logistic Regression baseline: sparse cleaner + agent wrapper (نفس AgentResult schema بتاع المشروع).

لازم يفضل ملف مستقل علشان joblib يعرف يحمّل الموديل من أي مكان (الـ orchestrator مثلا).
"""
import json
import time
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin


class SparseCleaner(BaseEstimator, TransformerMixin):
    """بيشيل أعمدة معينة (زي TransactionDT) وبيعمل clip للـ outliers (الداتا فيها قيم لحد 200+ sigma)."""

    def __init__(self, drop_idx=(), clip=5.0):
        self.drop_idx = drop_idx
        self.clip = clip

    def fit(self, X, y=None):
        self.keep_ = np.setdiff1d(np.arange(X.shape[1]), np.asarray(self.drop_idx, dtype=int))
        return self

    def transform(self, X):
        if len(self.keep_) != X.shape[1]:
            X = X[:, self.keep_]
        if sp.issparse(X):
            X = sp.csr_matrix(X, copy=True)
            X.data = np.clip(X.data, -self.clip, self.clip)
            return X
        return np.clip(X, -self.clip, self.clip)


class AgentResult(TypedDict):
    agent_name: str
    status: str
    risk_score: float
    risk_level: str
    evidence: list
    execution_time: float
    error: "str | None"


class LogisticRegressionAgent:
    name = "transaction_intelligence_logreg"

    def __init__(self, model_dir="artifacts_lr", preprocessor=None):
        """
        preprocessor: اختياري. لو عايز تدخل transaction خام (DataFrame) مرر الـ ColumnTransformer
        بتاع الـ preprocessing (preprocessor.joblib). غير كده analyze() بياخد الـ feature vector الجاهز.
        """
        d = Path(model_dir)
        self.pipe = joblib.load(d / "lr_pipeline.joblib")
        self.calibrator = joblib.load(d / "calibrator.joblib")
        self.cfg = json.loads((d / "config.json").read_text())
        self.preprocessor = preprocessor

    def _level(self, p):
        thr = self.cfg["threshold"]
        return "HIGH" if p >= thr else ("MEDIUM" if p >= thr / 2 else "LOW")

    def analyze(self, x) -> AgentResult:
        t0 = time.perf_counter()
        try:
            if isinstance(x, (pd.DataFrame, pd.Series, dict)):
                if self.preprocessor is None:
                    raise ValueError("raw transaction needs preprocessor=... in constructor")
                df = pd.DataFrame([x]) if isinstance(x, dict) else (
                    x.to_frame().T if isinstance(x, pd.Series) else x)
                x = self.preprocessor.transform(df)
            if x.ndim == 1:
                x = x.reshape(1, -1)

            p = float(self.calibrator.predict(self.pipe.predict_proba(x)[:, 1])[0])

            # Evidence: أكبر 3 features رفعت الـ risk (coefficient * قيمة الـ feature بعد التنضيف)
            xc = self.pipe.named_steps["clean"].transform(x)
            xc = xc.toarray()[0] if sp.issparse(xc) else xc[0]
            contrib = self.pipe.named_steps["clf"].coef_[0] * xc
            names = self.cfg["feature_names"]
            top = [i for i in np.argsort(contrib)[::-1][:3] if contrib[i] > 0]
            evidence = [f"{names[i].split('__', 1)[-1]} increases fraud risk (contribution {contrib[i]:+.2f})"
                        for i in top] or ["No strong risk-increasing features found"]

            level = self._level(p)
            if level == "LOW":
                evidence = ["No strong fraud indicators found by the logistic regression model"]

            return AgentResult(agent_name=self.name, status="completed", risk_score=round(p, 4),
                               risk_level=level, evidence=evidence,
                               execution_time=round(time.perf_counter() - t0, 4), error=None)
        except Exception as e:  # الـ orchestrator لازم يتعامل مع الـ failure
            return AgentResult(agent_name=self.name, status="failed", risk_score=0.0, risk_level="UNKNOWN",
                               evidence=[], execution_time=round(time.perf_counter() - t0, 4), error=str(e))
