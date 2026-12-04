"""Vectorised evaluation of the trained predictor (same trees, same calibration).
scikit-learn evaluates the 1,500 trees of the ensemble one by one, which takes close to a second
per call on a small machine; here all trees are walked at once with numpy."""
import numpy as np


class FastPredictor:
    def __init__(self, pred):
        self.iso = pred.iso
        self.models = []
        for m in pred.models:
            trees = [it[0] for it in m._predictors]
            n = max(len(t.nodes) for t in trees)
            T = len(trees)
            F = np.zeros((T, n), np.int64); TH = np.zeros((T, n)); L = np.zeros((T, n), np.int64)
            R = np.zeros((T, n), np.int64); LF = np.ones((T, n), bool); V = np.zeros((T, n)); ML = np.zeros((T, n), bool)
            depth = 0
            for i, t in enumerate(trees):
                nd = t.nodes; k = len(nd)
                F[i, :k] = nd["feature_idx"]; TH[i, :k] = nd["num_threshold"]; L[i, :k] = nd["left"]
                R[i, :k] = nd["right"]; LF[i, :k] = nd["is_leaf"].astype(bool); V[i, :k] = nd["value"]
                ML[i, :k] = nd["missing_go_to_left"].astype(bool)
                depth = max(depth, int(nd["depth"].max()) if "depth" in nd.dtype.names else k)
            self.models.append((F, TH, L, R, LF, V, ML, depth, float(np.ravel(m._baseline_prediction)[0])))

    def _proba(self, X, mdl):
        F, TH, L, R, LF, V, ML, depth, base = mdl
        T = F.shape[0]; rows = X.shape[0]
        ti = np.arange(T)[:, None]
        pos = np.zeros((T, rows), np.int64)
        for _ in range(depth + 1):
            f = F[ti, pos]; x = X[np.arange(rows)[None, :], f]
            left = np.where(np.isnan(x), ML[ti, pos], x <= TH[ti, pos])
            nxt = np.where(left, L[ti, pos], R[ti, pos])
            pos = np.where(LF[ti, pos], pos, nxt)
        raw = base + V[ti, pos].sum(0)
        return 1.0 / (1.0 + np.exp(-raw))

    def predict(self, X):
        P = np.stack([self._proba(X, m) for m in self.models])
        mu, sd = P.mean(0), P.std(0)
        p = self.iso.predict(mu)
        p2 = self.iso.predict(np.clip(mu + sd, 0, 1))
        return p, np.abs(p2 - p) + 1e-3
