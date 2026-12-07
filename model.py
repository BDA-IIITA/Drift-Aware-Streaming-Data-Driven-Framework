"""Risk models. XGBoost is the recommended primary candidate; baselines remain available."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_CHOICES = {"xgboost": "XGBoost (primary)", "logreg": "Logistic Regression (baseline)",
                 "hgb": "HistGradientBoosting (baseline)"}


def train_model(X_train, y_train, seed=42, name="xgboost", n_jobs=4):
    y_train = np.asarray(y_train, dtype=np.int8)
    if np.unique(y_train).size < 2:
        raise ValueError("Training split must contain both sepsis and non-sepsis rows.")
    pos_w = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install XGBoost with: pip install xgboost") from exc
        model = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_w, eval_metric="logloss",
            tree_method="hist", n_jobs=max(1, int(n_jobs)),
            random_state=seed
        )
        return model.fit(X_train, y_train)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
            class_weight="balanced", random_state=seed
        ).fit(X_train, y_train)
    if name != "logreg":
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_CHOICES)}.")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1500, class_weight="balanced",
                                  solver="lbfgs", random_state=seed))
    ]).fit(X_train, y_train)

     
def predict_in_batches(model, X, batch_size=2048):
    """Predict probabilities in bounded batches while preserving row order."""
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, max(1, int(batch_size))):
        end = min(n, start + max(1, int(batch_size)))
        out[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
    return out


def driver_weights(model, X_train: pd.DataFrame, y_train):
    if hasattr(model, "named_steps"):
        return pd.Series(model.named_steps["lr"].coef_[0], index=X_train.columns)
    corr = X_train.corrwith(pd.Series(y_train, index=X_train.index)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    imp = getattr(model, "feature_importances_", None)
    mag = pd.Series(imp, index=X_train.columns) if imp is not None else corr.abs()
    return mag * corr.map(lambda value: 1.0 if value == 0 else np.sign(value))
