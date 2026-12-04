"""v2 experiment: improvements (RAPP+), stronger baselines, and a load sweep.
Same paired seeds as run_all.py, so rows join with results/raw/runs.csv by (scenario, seed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiment
from src.sim import METHODS, V2
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for f in ("results/raw/runs_v2.csv", "results/raw/load_sweep.csv"):
        if os.path.exists(f): os.remove(f)
    experiment.main(n_seeds=n, workers=w, out="results/raw/runs_v2.csv", methods=METHODS + V2, record_first=False)
    for load in (1.0, 1.15, 1.3):
        experiment.main(n_seeds=max(3, n // 2), workers=w, out="results/raw/load_sweep.csv",
                        scenarios=["S1_degrade_cut", "S3_sudden_cut"],
                        methods=["FRR", "L2", "RAPP", "RAPP-noTight", "RAPP+"],
                        opts={"load": load}, record_first=False)
