"""
One-command reproduction of the RAPP experiment.

    python run_all.py              # full run (about 1-2 h on 2 cores)
    python run_all.py --quick      # 3 seeds per scenario, for a smoke test (a few minutes)

Steps:
 1. train + validate the failure predictor on disjoint seeds  -> models/predictor.pkl
 2. main experiment: 5 scenarios x N seeds x 10 methods       -> results/raw/runs.csv
 3. prediction-error sweep (RAPP, S1 and S4)                 -> results/raw/noise_sweep.csv
 4. representative time series (examples.py) + figures + statistics                                      -> results/figures, results/tables
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import examples, experiment, plots, train_predictor  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for d in ("models", "results/raw", "results/figures", "results/tables"):
        os.makedirs(d, exist_ok=True)
    n = 3 if a.quick else 30
    if a.retrain or not os.path.exists("models/predictor.pkl"):
        train_predictor.main(n_train=20 if a.quick else 120, n_val=5 if a.quick else 30,
                             n_test=5 if a.quick else 30)
    for f in ("results/raw/runs.csv", "results/raw/noise_sweep.csv"):
        if os.path.exists(f):
            os.remove(f)
    experiment.main(n_seeds=n, workers=a.workers)
    for sig in (0.0, 0.5, 1.0, 2.0, 3.0):
        experiment.main(n_seeds=max(3, n // 2), workers=a.workers, out="results/raw/noise_sweep.csv",
                        scenarios=["S1_degrade_cut", "S4_flapping"], methods=["RAPP"],
                        opts={"pred_noise": sig}, record_first=False)
    examples.main()
    plots.main()
