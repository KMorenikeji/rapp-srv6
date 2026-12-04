"""v4 experiments for the journal revision.
  python run_v4.py mig      # predict-then-migrate baseline (after Zhai et al., Comput. Netw. 2023) -> results/raw/runs_mig.csv
  python run_v4.py realtm   # traffic from measured Abilene traffic matrices                       -> results/raw/runs_realtm.csv
The emulation check is in emu/ (see emu/README.md)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiment
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    what = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if what == "mig":
        experiment.main(n_seeds=30, workers=w, out="results/raw/runs_mig.csv", methods=["MIG"], record_first=False)
    elif what == "realtm":
        experiment.main(n_seeds=30, workers=w, out="results/raw/runs_realtm.csv",
                        methods=["FRR", "FRR-PS", "L2", "MIG", "RAPP", "RAPP+"], opts={"realtm": True}, record_first=False)
