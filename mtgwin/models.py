"""Stage 0 models. All share fit(X, y, Xv, yv, meta, metav) / predict(X, meta)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import MaxAbsScaler


class ConstantBaseline:
    """Predict the training win rate for every game. Anything useful must beat this."""

    name = "const"

    def fit(self, X, y, Xv, yv, meta, metav):
        self.p = float(np.mean(y))
        return self

    def predict(self, X, meta):
        return np.full(X.shape[0], self.p)


class GroupMeanBaseline:
    """Win rate by a categorical column (e.g. color pair), shrunk toward the global rate."""

    def __init__(self, col: str, k: float = 50.0, name: str = "colors_shrunk"):
        self.col, self.k, self.name = col, k, name

    def fit(self, X, y, Xv, yv, meta, metav):
        self.p0 = float(np.mean(y))
        df = pd.DataFrame({"g": meta[self.col].to_numpy(), "y": y})
        agg = df.groupby("g")["y"].agg(["sum", "count"])
        self.table = ((agg["sum"] + self.k * self.p0) / (agg["count"] + self.k)).to_dict()
        return self

    def predict(self, X, meta):
        g = pd.Series(meta[self.col].to_numpy())
        return g.map(self.table).fillna(self.p0).to_numpy(dtype=float)


class LogisticModel:
    """L2 logistic regression on card counts + context; C chosen on validation log loss."""

    name = "logreg"

    def __init__(self, grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
        self.grid = grid

    def fit(self, X, y, Xv, yv, meta, metav):
        self.scaler = MaxAbsScaler().fit(X)
        Xs, Xvs = self.scaler.transform(X), self.scaler.transform(Xv)
        best = None
        for C in self.grid:
            m = LogisticRegression(C=C, max_iter=2000).fit(Xs, y)
            ll = log_loss(yv, m.predict_proba(Xvs)[:, 1], labels=[0, 1])
            if best is None or ll < best[0]:
                best = (ll, C, m)
        self.val_log_loss, self.C, self.model = best
        return self

    def predict(self, X, meta):
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]

    def coefficients(self, names: list[str]) -> pd.DataFrame:
        """Coefficients on max-abs-scaled features (comparable across cards)."""
        coef = self.model.coef_.ravel()
        return (
            pd.DataFrame({"feature": names, "coef": coef})
            .sort_values("coef", ascending=False)
            .reset_index(drop=True)
        )


class LGBMModel:
    """Gradient boosting with early stopping on the validation split."""

    name = "lightgbm"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, y, Xv, yv, meta, metav):
        self.model = lgb.LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=5.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        Xf = sparse.csr_matrix(X, dtype=np.float32)
        Xvf = sparse.csr_matrix(Xv, dtype=np.float32)
        common = dict(eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
        try:  # newer LightGBM renamed eval_set -> eval_X / eval_y
            self.model.fit(Xf, y, eval_X=Xvf, eval_y=yv, **common)
        except TypeError:
            self.model.fit(Xf, y, eval_set=[(Xvf, yv)], **common)
        self.best_iteration = int(self.model.best_iteration_ or self.model.n_estimators)
        self.val_log_loss = float(self.model.best_score_["valid_0"]["binary_logloss"])
        return self

    def predict(self, X, meta):
        return self.model.predict_proba(sparse.csr_matrix(X, dtype=np.float32))[:, 1]

    def importances(self, names: list[str]) -> pd.DataFrame:
        gain = self.model.booster_.feature_importance(importance_type="gain")
        return (
            pd.DataFrame({"feature": names, "gain": gain})
            .sort_values("gain", ascending=False)
            .reset_index(drop=True)
        )
