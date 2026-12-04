# RAPP: Risk-Aware Predictive Protection for multi-tenant SRv6 networks

Code, data and raw results for the manuscript "Predictive Joint Control of SRv6 Path Selection and
Kubernetes Scaling to Prevent Packet Loss Under Link Failures in Multi-Tenant Networks"
(M.T. Kolade, submitted to Computer Networks).

RAPP is a controller with four layers:
- Layer 0: BFD with TI-LFA fast reroute, kept as a safety floor.
- Layer 1: a calibrated tree-ensemble link-failure predictor with a 15 s horizon.
- Layer 2: a risk-aware model predictive controller over SR Policy segment-list weights.
- Layer 3: Kubernetes pre-scaling.

It is evaluated in a fluid simulator of the Abilene and NSFNET backbones and checked on a packet-level SRv6 emulation (`emu/`).

## Layout

| Path | Content |
|---|---|
| `src/` | simulator, predictor, MPC, baselines, experiment driver, statistics and figure code |
| `src/config.py` | every parameter, with its source |
| `emu/` | Linux network-namespace emulation (kernel SRv6, netem links, BFD-like probing); see `emu/README.md` |
| `data/abilene_tm_samples.json` | samples from the measured Abilene traffic matrices (Zhang, 2004) used by the real-traffic runs |
| `models/predictor.pkl` | trained predictor (scikit-learn 1.9; retrain with `--retrain` for other versions) |
| `results/raw/*.csv` | one row of metrics per run, for every experiment in the paper |
| `METHODS.md` | full description of the model, scenarios, metrics and statistics |

## Reproduce

```
pip install -r requirements.txt
python run_all.py --quick          # smoke test, a few minutes
python run_all.py                  # predictor + main experiment (v1 methods)
python run_v2.py                   # RAPP+, FRR-PS, load sweep
python run_podstart.py             # pod start-up sweep
python run_v3.py state|nsfnet|shift   # robustness tests (NSFNET: set RAPP_TOPO=nsfnet)
python run_v4.py mig|realtm        # predict-then-migrate baseline, measured traffic matrices
```

Every method sees the same impairments, demand and noise for a given seed (common random numbers), so rows join by `(scenario, seed)`.

## Data sources

- Abilene topology and traffic matrices: Y. Zhang, https://www.cs.utexas.edu/~yzhang/research/AbileneTM/ (Zhang et al., ACM SIGMETRICS Perform. Eval. Rev. 31 (2003) 206-217).
- NSFNET topology: SNDlib (Orlowski et al., Networks 55 (2010) 276-286).

## Licence

MIT. Please cite the paper if you use this code.
