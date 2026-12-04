"""v3 experiments: stateful accounting (Abilene), second topology, failure-profile shift."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiment
M = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    what = sys.argv[1]
    if what == "state":
        out = "results/raw/runs_v3_state.csv"
        if os.path.exists(out): os.remove(out)
        experiment.main(n_seeds=30, workers=2, out=out, methods=M, record_first=False)
    elif what == "nsfnet":
        out = "results/raw/runs_v3_nsfnet.csv"
        if os.path.exists(out): os.remove(out)
        experiment.main(n_seeds=30, workers=2, out=out, methods=M, record_first=False)
    elif what == "shift":
        out = "results/raw/runs_v3_shift.csv"
        if os.path.exists(out): os.remove(out)
        for name, prof in [("fast", {"D": (5.0, 15.0)}), ("faint", {"per_max": (0.005, 0.02), "cap_drop": (0.05, 0.15)})]:
            experiment.main(n_seeds=30, workers=2, out=out, scenarios=["S1_degrade_cut"], methods=M,
                            opts={"profile": prof, "shift": name}, record_first=False)
