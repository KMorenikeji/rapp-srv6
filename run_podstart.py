"""Sensitivity of loss to container start-up time (S1, S3; 15 paired seeds)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiment
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    out = "results/raw/pod_start_sweep.csv"
    if os.path.exists(out): os.remove(out)
    for ps in [(3.0, 8.0), (1.0, 2.0), (0.2, 0.5), (0.05, 0.1)]:
        experiment.main(n_seeds=15, workers=2, out=out, scenarios=["S1_degrade_cut", "S3_sudden_cut"],
                        methods=["FRR", "FRR-PS", "L2", "RAPP", "RAPP+WS"], opts={"pod_start": ps}, record_first=False)
