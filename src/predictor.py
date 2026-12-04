"""
Link failure predictor (Layer 1).

Input : per-link telemetry history (packet error rate from INT/STAMP loss counters,
        link operational-rate factor, up/down history).
Output: p_l = P(link l goes hard-down within the next PRED_HORIZON seconds)
        and an uncertainty sigma_l (spread across an ensemble).

Only exogenous, routing-independent features are used, so the predictor
behaves the same under every control method (no policy-induced distribution shift).
Model: bootstrap ensemble of gradient-boosted trees (strong, cheap tabular
baseline, cf. [32],[49],[70]) + isotonic calibration of the ensemble mean,
because the controller consumes probabilities, not hard labels [62].
"""
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from . import config as C

FEATURES = ["per_1s", "per_5s", "per_15s", "per_max_5s", "logper_slope_5s",
            "logper_slope_15s", "capf_now", "capf_drop_15s", "capf_slope_15s",
            "spike_frac_15s", "downs_60s", "time_since_up"]

W1, W5, W15, W60 = (int(round(x / C.DT)) for x in (1.0, 5.0, 15.0, 60.0))


def _slope(y):
    """OLS slope per column of y (window x links), per second."""
    n = y.shape[0]
    x = (np.arange(n) - (n - 1) / 2.0) * C.DT
    return (x[:, None] * (y - y.mean(0))).sum(0) / (x ** 2).sum()


def features_at(per, capf, up, s):
    """Feature matrix (n_links x n_features) at simulation step s using history [.. s]."""
    lo15 = max(0, s - W15 + 1)
    win15_per = per[lo15:s + 1]
    win5_per = per[max(0, s - W5 + 1):s + 1]
    win1_per = per[max(0, s - W1 + 1):s + 1]
    lp15 = np.log10(win15_per + 1e-6)
    lp5 = np.log10(win5_per + 1e-6)
    cf15 = capf[lo15:s + 1]
    lo60 = max(0, s - W60 + 1)
    u60 = up[lo60:s + 1].astype(int)
    downs = (np.diff(u60, axis=0) == -1).sum(0) if u60.shape[0] > 1 else np.zeros(per.shape[1])
    # time since last up-transition (or since start), capped at 120 s
    tsu = np.full(per.shape[1], 120.0)
    lo120 = max(0, s - int(120 / C.DT))
    u120 = up[lo120:s + 1].astype(int)
    if u120.shape[0] > 1:
        d = np.diff(u120, axis=0)
        for l in np.where((d == 1).any(0))[0]:
            last = np.where(d[:, l] == 1)[0][-1]
            tsu[l] = (u120.shape[0] - 1 - last) * C.DT
    F = np.column_stack([
        win1_per.mean(0), win5_per.mean(0), win15_per.mean(0), win5_per.max(0),
        _slope(lp5) if lp5.shape[0] > 2 else np.zeros(per.shape[1]),
        _slope(lp15) if lp15.shape[0] > 2 else np.zeros(per.shape[1]),
        capf[s], cf15[0] - capf[s],
        _slope(cf15) if cf15.shape[0] > 2 else np.zeros(per.shape[1]),
        (win15_per > 0.005).mean(0), downs, tsu,
    ])
    return F


def label_at(up, s):
    """1 if the link is up now and goes down within the horizon."""
    h = int(C.PRED_HORIZON / C.DT)
    fut = up[s + 1:s + 1 + h]
    return ((~fut).any(0)) & up[s]


class Predictor:
    def __init__(self):
        self.models = []
        self.iso = None

    def fit(self, X, y, w, Xval, yval, seed=0):
        rng = np.random.default_rng(seed)
        self.models = []
        for m in range(C.N_ENSEMBLE):
            idx = rng.integers(0, len(y), len(y))
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                 max_leaf_nodes=31, l2_regularization=1.0,
                                                 random_state=seed + m)
            clf.fit(X[idx], y[idx], sample_weight=w[idx])
            self.models.append(clf)
        raw = self._raw(Xval)[0]
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, yval)
        return self

    def _raw(self, X):
        P = np.stack([m.predict_proba(X)[:, 1] for m in self.models])
        return P.mean(0), P.std(0)

    def predict(self, X):
        mu, sd = self._raw(X)
        p = self.iso.predict(mu)
        # map spread through local slope of the calibration curve (approximate)
        p2 = self.iso.predict(np.clip(mu + sd, 0, 1))
        sigma = np.abs(p2 - p) + 1e-3
        return p, sigma

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
