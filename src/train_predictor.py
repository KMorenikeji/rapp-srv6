"""
Train and validate the failure predictor on telemetry generated with seeds that
are disjoint from every test seed (no-oracle boundary, cf. [54]).

Outputs:
  models/predictor.pkl
  results/raw/predictor_eval.npz   (scores and labels on held-out runs, lead times)
"""
import time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from . import config as C
from .failures import generate_training
from .predictor import Predictor, features_at, label_at
from .topology import Network

T_TRAIN = 600.0
TRAIN_SEED0, VAL_SEED0, TEST_SEED0 = 10_000, 20_000, 30_000


def build_set(seeds, n_links, neg_keep=0.15, rng=None):
    n_steps = int(T_TRAIN / C.DT)
    Xs, ys, ws, meta = [], [], [], []
    for sd in seeds:
        r = np.random.default_rng(sd)
        imp = generate_training(n_links, n_steps, r)
        for s in range(int(30 / C.DT), n_steps - int(C.PRED_HORIZON / C.DT) - 1, C.STEPS_PER_CTRL):
            up_now = imp.up[s]
            F = features_at(imp.per, imp.capf, imp.up, s)
            y = label_at(imp.up, s)
            keep = up_now.copy()
            if rng is not None:
                keep &= (y | (rng.random(n_links) < neg_keep))
            Xs.append(F[keep]); ys.append(y[keep])
            ws.append(np.where(y[keep], 1.0, 1.0 / neg_keep if rng is not None else 1.0))
            meta.append(np.column_stack([np.full(keep.sum(), sd), np.full(keep.sum(), s),
                                         np.where(keep)[0]]))
    return np.vstack(Xs), np.concatenate(ys).astype(int), np.concatenate(ws), np.vstack(meta), None


def lead_times(pred, seeds, n_links, thr=0.5):
    """For every hard-down event with a precursor, time between the first alarm
    (p > thr within the 60 s before the cut) and the cut; also false-alarm rate."""
    n_steps = int(T_TRAIN / C.DT)
    leads, missed, fa, link_hours = [], 0, 0, 0.0
    by_type = {}
    for sd in seeds:
        r = np.random.default_rng(sd)
        imp = generate_training(n_links, n_steps, r)
        ctrl = list(range(int(30 / C.DT), n_steps - 1, C.STEPS_PER_CTRL))
        P = np.zeros((len(ctrl), n_links))
        for j, s in enumerate(ctrl):
            P[j] = pred.predict(features_at(imp.per, imp.capf, imp.up, s))[0]
            P[j][~imp.up[s]] = 0
        times = np.array(ctrl) * C.DT
        cut_windows = np.zeros_like(P, dtype=bool)
        for ev in imp.events:
            if ev["cut"] is None:
                continue
            l = ev["link"]
            m = (times >= ev["cut"] - 60) & (times < ev["cut"])
            alarm = np.where(m & (P[:, l] > thr))[0]
            lead = ev["cut"] - times[alarm[0]] if len(alarm) else np.nan
            by_type.setdefault(ev["type"], []).append(lead)
            if np.isnan(lead):
                missed += 1
            else:
                leads.append(lead)
            cut_windows[(times >= ev["cut"] - 60) & (times <= ev["end"] + 10), l] = True
        # false alarm: alarm onset outside any pre-cut window
        on = (P > thr) & ~cut_windows
        fa += ((np.diff(on.astype(int), axis=0) == 1).sum())
        link_hours += n_links * (times[-1] - times[0]) / 3600
    return np.array(leads), missed, fa / link_hours, by_type


def main(n_train=120, n_val=30, n_test=30):
    t0 = time.time()
    net = Network()
    L = net.n_links
    rng = np.random.default_rng(7)
    X, y, w, _, _ = build_set(range(TRAIN_SEED0, TRAIN_SEED0 + n_train), L, rng=rng)
    Xv, yv, wv, _, _ = build_set(range(VAL_SEED0, VAL_SEED0 + n_val), L)
    print(f"train {X.shape}, pos {y.mean():.4f}; val {Xv.shape}, pos {yv.mean():.4f}  [{time.time()-t0:.0f}s]")
    pred = Predictor().fit(X, y, w, Xv, yv)
    Xt, yt, wt, mt, _ = build_set(range(TEST_SEED0, TEST_SEED0 + n_test), L)
    p, sig = pred.predict(Xt)
    auc, ap, brier = roc_auc_score(yt, p), average_precision_score(yt, p), brier_score_loss(yt, p)
    leads, missed, far, by_type = lead_times(pred, range(TEST_SEED0, TEST_SEED0 + n_test), L)
    print(f"held-out: ROC-AUC {auc:.3f}  PR-AUC {ap:.3f}  Brier {brier:.4f}  "
          f"median lead {np.nanmedian(leads):.1f}s  missed {missed}  false alarms/link-h {far:.3f}")
    for k, v in by_type.items():
        v = np.array(v)
        print(f"   {k}: n={len(v)} detected={np.mean(~np.isnan(v)):.2f} median lead={np.nanmedian(v) if (~np.isnan(v)).any() else float('nan'):.1f}s")
    pred.save("models/predictor.pkl")
    np.savez("results/raw/predictor_eval.npz", p=p, sigma=sig, y=yt, leads=leads, missed=missed,
             far=far, auc=auc, ap=ap, brier=brier,
             lead_types=np.array(list(by_type.keys())),
             lead_vals=np.array([np.array(v, dtype=float) for v in by_type.values()], dtype=object),
             feat_importance=_perm_importance(pred, Xt, yt))
    print(f"done [{time.time()-t0:.0f}s]")


def _perm_importance(pred, X, y, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(n, len(y)), replace=False)
    Xs, ys = X[idx], y[idx]
    base = average_precision_score(ys, pred.predict(Xs)[0])
    imp = []
    for j in range(Xs.shape[1]):
        Xp = Xs.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp.append(base - average_precision_score(ys, pred.predict(Xp)[0]))
    return np.array(imp)


def C_FEATURES():
    from .predictor import FEATURES
    return FEATURES


if __name__ == "__main__":
    main()
