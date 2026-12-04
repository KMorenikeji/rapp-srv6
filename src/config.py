"""
Global parameters for the RAPP experiment
(Risk-Aware Predictive Protection for multi-tenant SRv6 networks with container VNFs).

Every number here is either taken from, or justified by, the reviewed literature.
The bracketed numbers refer to Literature_review_notes.md.
"""
import os
import numpy as np
TOPO = os.environ.get("RAPP_TOPO", "abilene")

# ---------------------------------------------------------------- time base
DT = 0.05            # simulation step [s]; 20 Hz telemetry, cf. INT at 25-50 Hz needed to see short events [80]
T_SIM = 300.0        # length of one run [s]
WARMUP = 20.0        # s, metrics ignore the first WARMUP seconds
CTRL_PERIOD = 0.5    # s, controller / predictor decision cadence (near-RT loop 10 ms-1 s [4])
STEPS_PER_CTRL = int(round(CTRL_PERIOD / DT))

# ---------------------------------------------------------------- network
LINK_CAP = 10.0      # Gbps per direction (Abilene backbone was 10G)
BUFFER_MS = 25.0     # link buffer expressed in ms of line rate
VNF_BUFFER_MS = 20.0 # VNF pool input buffer in ms of service rate

# ---------------------------------------------------------------- tenants (diagram: tenants A, B, C)
TENANTS = ["A", "B", "C"]
TENANT_INGRESS = {"A": "STTL", "B": "LOSA", "C": "HSTN"}
TENANT_EGRESS = {"A": "NYCM", "B": "WASH", "C": "CHIN"}
if TOPO == "nsfnet":
    TENANT_INGRESS = {"A": "SEA", "B": "PAL", "C": "HOU"}
    TENANT_EGRESS = {"A": "PRI", "B": "CPK", "C": "ANN"}  # per-tenant egress PE towards the data centre / Internet (diagram)
TENANT_DEMAND = {"A": 3.0, "B": 2.5, "C": 3.0}      # Gbps mean offered load (N-1 feasible only with a good split)
TENANT_WEIGHT = {"A": 10.0, "B": 3.0, "C": 1.0}      # A critical, B standard, C best effort
K_PATHS = 4                           # max candidate segment lists per tenant (gains flatten after 3-4 [14],[67])
MAX_STRETCH = 1.8                     # latency stretch bound for candidate paths [11]

# ---------------------------------------------------------------- service chain (diagram: FW, DPI shared; NAT, LB per tenant)
SITES = ["DNVR", "KSCY", "HSTN", "IPLS", "ATLA", "WASH"]  # edge DC sites hosting container VNFs
if TOPO == "nsfnet":
    SITES = ["SLC", "BOU", "LIN", "CHA", "PIT", "ATL"]
MU_SHARED = 2.5      # Gbps one FW+DPI replica can process (shared pool)
MU_TENANT = 1.5      # Gbps one NAT+LB replica can process (per-tenant pool)
HPA_TARGET = 0.70    # HPA target utilisation
HPA_PERIOD = 15.0    # s, HPA sync period (Kubernetes default)
HPA_WINDOW = 30.0    # s, metrics averaging window seen by HPA
HPA_SCALE_DOWN_STAB = 300.0  # s, default scale-down stabilisation
POD_START = (3.0, 8.0)       # s, uniform pod start + readiness (image cached) [48],[74]
MIN_REPLICAS = 1

# ---------------------------------------------------------------- reactive mechanisms
BFD_INTERVAL = 0.015         # s, BFD tx interval
BFD_MULT = 3                 # detect after 3 missed packets
BFD_HOLDDOWN = 5.0           # s before a session may come back up
OSPF_DEAD = 3.0              # s, tuned fast-hello dead interval
OSPF_SPF_FIB = 0.5           # s, SPF + FIB programming
CTRL_REOPT_DELAY = 1.0       # s, SDN controller post-failure reconvergence (FRR -> post-convergence path)

# ---------------------------------------------------------------- predictor
PRED_HORIZON = 15.0          # s, label = hard failure within next 15 s (protection horizon, cf. 10 s in [54]; must exceed pod start-up time)
N_ENSEMBLE = 5

# ---------------------------------------------------------------- threshold baseline (AI-MRCE style [54])
THR_P = 0.5
THR_PERSIST = 3              # consecutive 1 s decisions
THR_CADENCE = 1.0

# ---------------------------------------------------------------- L2 split baseline [14]
L2_PERIOD = 5.0              # s, re-optimisation period (limited by link-state collection)

# ---------------------------------------------------------------- proposed MPC
MPC_N = 10                   # horizon steps of CTRL_PERIOD (=5 s)
RHO_KNEE = 0.75              # utilisation above which congestion cost starts
RHO_CAP = 0.92               # utilisation cap (chance-tightened)
VNF_RHO_CAP = 0.90
Z_ALPHA = 1.645              # 95 % one-sided chance constraint
W_CONG = 50.0                # congestion cost weight
W_PEN = 2000.0               # soft-constraint penalty weight
W_LAT = 0.6                  # latency-stretch preference weight
W_RISK = 4.0                 # risk-exposure weight (per unit failure probability)
W_PER = 40.0                 # weight on measured packet error rate
W_DU = 8.0                   # rate-of-change (Delta u) penalty
RISK_HOLD = 20.0             # s, peak-hold of risk (hysteresis on the risk input)
PRESCALE_P = 0.15            # risk that triggers K8s pre-scaling
PRESCALE_HOLD = 60.0         # s, keep pre-scaled replicas after risk falls
PRESCALE_MARGIN = 1.2        # capacity margin on contingency load

WEIGHT_STEPS = 16             # SR policy weight granularity (1/16 of a tenant's traffic)
PER_SMOOTH = 5.0            # s, PER averaging window fed to the MPC (filters 0.3-2 s noise spikes)
PER_DEADZONE = 0.003        # PER below this is treated as noise by the MPC
RISK_DEADZONE = 0.10        # failure probability below this is treated as noise by the MPC
BG_MAX_ARC = 1.5            # Gbps of background on the busiest arc

RNG = np.random.default_rng

# ---------------------------------------------------------------- RAPP+ extensions (v2)
RHO_N1 = 0.95               # post-contingency utilisation above which the N-1 term charges
W_N1 = 30.0                 # weight of the N-1 contingency term (sum over single-link contingencies)
N1_EPS = 0.05               # smoothing of the proportional head-end redistribution in the N-1 gradient
WS_MARGIN = 1.1             # warm-standby capacity margin on the worst single-link contingency load
PRIO_CLASS = {"A": 0, "B": 1, "C": 2}   # strict priority classes at congested links / shared pools; background = class 2
