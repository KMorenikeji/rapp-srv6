# RAPP experiment: what was done and why

This file explains every process in the experiment so it can be written up as the Methods
section. The bracketed numbers [n] refer to entries in `Literature_review_notes.md`.

## 1. Research question

Can a controller that predicts link failures and acts on them before they happen reduce
packet loss in a multi-tenant SRv6 network whose service chains run as Kubernetes
containers, compared with today's reactive mechanisms (OSPF, BFD + TI-LFA fast reroute),
with a threshold-triggered proactive switch (AI-MRCE style [54]) and with a reactive
utilisation-aware traffic split [14]?

## 2. System model (mirrors the architecture diagram)

**Network.** The Abilene backbone (11 SRv6 routers, 14 links, 10 Gbps per direction,
propagation delay from distance) is the SRv6 domain (`src/topology.py`). Each link is
modelled in both directions with a 25 ms buffer.

**Tenants.** Three tenants, as in the diagram:

| Tenant | Ingress PE | Egress PE | Mean load | Priority weight |
|---|---|---|---|---|
| A (critical) | Seattle | New York | 3.0 Gbps | 10 |
| B (standard) | Los Angeles | Washington | 2.5 Gbps | 3 |
| C (best effort) | Houston | Chicago | 3.0 Gbps | 1 |

Each tenant has its own egress PE towards the data centre / Internet, as in the diagram. Each tenant's load varies
slowly (±8 % sinusoid with a 120 s period) plus correlated (AR(1)) noise. Background
cross traffic between all router pairs follows IGP shortest paths (gravity model, busiest
link carries 1.5 Gbps).

**Service chain.** The chain is Firewall → DPI (shared by all tenants) → NAT → LB (one per
tenant). It can be hosted at six edge sites (Denver, Kansas City, Houston, Indianapolis,
Atlanta, Washington). Each tenant has up to K = 4 candidate SRv6 segment lists (tenant C has 3 that satisfy the stretch bound) (ingress, chain
site, egress), chosen as the shortest paths with the least link overlap and at most
1.8× stretch. Each segment list is tied to the site that hosts that tenant's chain instance,
exactly like the SID list in the diagram (SID 1 Ingress … SID 6 Egress).

**Container VNFs.** At each site there is one shared FW+DPI pool (2.5 Gbps per replica) and
one NAT+LB pool per tenant (1.5 Gbps per replica). Each pool is a fluid queue with a 20 ms
buffer. A pool's capacity is its ready replicas × the per-replica rate.

**Kubernetes model.** The standard Horizontal Pod Autoscaler is reproduced:
- 15 s sync period, 70 % target, 30 s metric window
- CPU utilisation capped at 100 %, so an overloaded pool is under-measured
- scale-up limited to max(4 pods, +100 %) per period
- 300 s scale-down stabilisation

New pods become ready after a random 3–8 s start-up time with a cached image [48], [74].

## 3. Failure model (`src/failures.py`)

Per link and per 50 ms step, the generator produces up/down state, packet error rate (PER)
and a capacity factor. The event types are:

- **Degradation → cut (S1):** PER and capacity worsen over 20–60 s along a nonlinear
  escalation (exponent 1.5–3) with brownout pulses, as in the staged profile of [54].
  Peak PER is 2–15 % and capacity loss 20–50 %. A hard cut follows, repaired after 60–120 s.
- **Brownout (S2):** the same degradation without a cut; the link recovers.
- **Sudden cut (S3):** a hard cut with no warning.
- **Flapping (S4):** the link goes down for 0.5–3 s and up for 3–8 s, repeatedly for
  40–70 s, preceded by weak PER bursts.
- **Failure-free (S5):** no event, only noise. Used to measure false activations and overhead.

Background noise in every run: short PER spikes (0.3–2 s, up to 2 %, about one per 90 s per
link) and log-normal measurement jitter. In S1–S4 the event link is drawn at random from the
links on the tenants' primary paths, with the onset between 60 and 120 s. An LP check
(`results/tables/n_minus_1_headroom.csv`) gives, for each link, the best possible maximum
utilisation after that link fails, using the candidate paths, mean demands and IGP-rerouted
background.
- Five of the nine event links are N-1 feasible (best possible ≤ 0.75): STTL–DNVR, LOSA–HSTN,
  DNVR–KSCY, CHIN–NYCM and NYCM–WASH.
- Four are not (1.02–1.05): KSCY–IPLS, HSTN–ATLA, IPLS–CHIN and ATLA–WASH. After these cuts,
  every surviving candidate path shares one bottleneck, so some congestion loss cannot be
  avoided by any routing.

Figure 16 separates the two groups. This keeps the test honest: no routing method can
create capacity that is not there. Runs last 300 s,
and the first 20 s are excluded as warm-up.

## 4. Simulator (`src/sim.py`)

The simulator is a discrete-time fluid model with a 50 ms step (20 Hz telemetry; [80] shows
25–50 Hz INT is needed). Each step:

1. **BFD.** Probes are sent every 15 ms, and a session goes down after 3 consecutive misses.
   On a lossy link this happens with probability 1 − (1 − PER³)^(probes per step). This is
   why BFD flaps on degrading links. There is a 5 s hold-down before the session comes back.
2. **OSPF.** A link is declared down after a 3 s dead interval + 0.5 s SPF/FIB, and back up
   5 s after it recovers. Background traffic follows OSPF.
3. **Control.** The method under test sets the split U[tenant, path] (SR Policy weights at
   the head-end [2]).
4. **Link queues.** q ← clip(q + (load − capacity)·Δt, 0, buffer); traffic above the buffer
   is dropped. Each path's delivered fraction is the product of its per-hop survival
   (link down × PER × overflow).
5. **VNF pools.** The same fluid queue, applied to the traffic routed to each site.
6. **Kubernetes.** The HPA reconciles every 15 s; pending pods become ready.
7. **Accounting.**
   - offered and delivered traffic per tenant
   - loss split by cause, using log-share attribution: blackhole on a dead link, PER,
     link overflow, VNF overflow
   - traffic-weighted end-to-end delay (propagation + link queues + VNF queues)
   - rerouted traffic (churn) and traffic sent off the primary path
   - replica-seconds

**Common random numbers.** For a given seed, every method sees exactly the same
impairments, demand, background and noise, so comparisons are paired.

**Approximation to state when writing up.** Downstream links see the offered (not thinned)
load, which is the usual fluid simplification.

## 5. Methods compared

| Method | Description |
|---|---|
| **OSPF** | Single shortest path; reroutes only after OSPF detects the cut (3.5 s). |
| **FRR** | BFD (45 ms) + TI-LFA-style local repair to the precomputed backup path. Reverts when BFD is up again. HPA autoscaling. |
| **THR** | AI-MRCE style [54]. The same predictor; if p > 0.5 for 3 consecutive 1 s decisions on a primary-path link, the whole tenant moves to the best path avoiding that link. One action, no capacity check. Reverts after 60 s healthy (the revert rule was added for fairness). FRR floor and HPA. |
| **L2** | Reactive utilisation-aware split [14]: every 5 s, minimise Σ ρ² over the candidate paths using measured capacities. FRR floor and HPA. |
| **RAPP** | The proposed controller (section 6). |

The ablations are RAPP without the predictor, without K8s pre-scaling, without chance
tightening and without the Δu penalty, plus RAPP with a perfect (oracle) predictor.

**Weight granularity.** For both RAPP and L2, weights are quantised to 1/16 of a tenant's
traffic, and changes smaller than one bucket are skipped, because SR Policy weights are small
integers. The data-plane FRR floor still acts within one step when BFD fires.

## 6. RAPP: the proposed controller

**Layer 0, FRR floor.** Kept so that hard cuts are always repaired within about 50 ms [61].

**Layer 1, failure predictor (`src/predictor.py`, `src/train_predictor.py`).**
- Output: the probability that a link goes hard-down within the next 15 s, with an
  uncertainty estimate.
- Features: 12 routing-independent features from 1, 5, 15 and 60 s windows. These cover
  PER level, maximum and log-slope; capacity factor, drop and slope; PER spike fraction;
  number of down events in 60 s; and time since the link was last up.
- Model: a bootstrap ensemble of 5 gradient-boosted tree classifiers. The ensemble mean is
  calibrated with isotonic regression, and uncertainty comes from the ensemble spread.
- Data: trained on 120 runs of 600 s, validated (calibration) on 30 and tested on 30. All are
  mixed episodes with seeds disjoint from the test scenarios, so the predictor never sees
  test data (the no-oracle boundary of [54]).

**Layer 2, MPC (`src/mpc.py`).** Every 0.5 s the controller solves a 10-step (5 s) horizon
problem over the split U[i, k, j].
- Cost terms:
  - congestion cost above a 0.75 utilisation knee
  - a soft capacity cap of 0.92, tightened by z₉₅·σ of the forecast load (chance
    constraint [1], [4]) — this is a utilisation cap, which keeps queues and loss bounded
    with linear terms [77]
  - a VNF capacity penalty that uses the replicas expected to be ready at each horizon step,
    so traffic is not moved before pods are up
  - expected loss: tenant weight × traffic × (40·PER + 4·cumulative failure probability +
    0.6·latency stretch)
  - a Δu smoothness penalty
- Inputs:
  - demand forecast: Holt linear smoothing; its σ grows with the square root of the horizon
  - PER: 5 s average with a 0.3 % dead-zone
  - risk: the predicted probability with a 0.1 dead-zone, held for 20 s with decay as
    hysteresis, turned into a per-step hazard
- Solver: accelerated projected gradient with backtracking and warm start. The projection is
  onto the per-tenant simplex, with paths through BFD-down links masked out.
- Only the first step is applied (receding horizon).

**Layer 3, Kubernetes pre-scaling.** Replicas are ordered (as a floor over the HPA, held
60 s) for two loads:
- (a) the loads the MPC plans over its horizon
- (b) the contingency split that would apply if every link with risk > 0.15 failed

Pre-scaling only happens where these loads exceed what is already provisioned, with a 1.2
margin and a 0.9 utilisation cap.

## 7. Experimental design

- 5 scenarios × 30 seeds × 10 methods = 1,500 paired runs (`src/experiment.py`).
- Prediction-error sweep: Gaussian noise with σ ∈ {0, 0.5, 1, 2, 3} added to the predictor's
  logit; RAPP only, S1 and S4, 15 seeds each.
- Event window: from event onset to 30 s after the event ends (S5: the whole run).
- Metrics:
  - event-window and whole-run loss, total and per tenant
  - loss by cause
  - p95 delay of tenant A
  - SLA violation share for tenant A (1 s bins with loss > 1 % or delay > 40 ms)
  - churn, off-primary traffic, replica-seconds and MPC solve time
- Statistics:
  - mean with 95 % bootstrap CI (2,000 resamples)
  - paired Wilcoxon signed-rank test, RAPP vs each other method, per scenario
  - share of seeds where RAPP was better

## 8. Key results (30 paired seeds per scenario)

Event-window packet loss (%), mean:

| Scenario | OSPF | FRR | THR | L2 | RAPP |
|---|---|---|---|---|---|
| S1 degradation then cut | 6.90 | 6.18 | 6.61 | 2.19 | 1.14 |
| S2 brownout | 1.29 | 1.91 | 7.84 | 1.17 | 0.45 |
| S3 sudden cut | 12.37 | 11.05 | 12.10 | 5.15 | 4.04 |
| S4 flapping | 5.42 | 6.27 | 7.26 | 2.46 | 0.38 |
| S5 failure-free | 0.081 | 0.081 | 0.081 | 0.109 | 0.051 |

- RAPP beats every baseline in every failure scenario (Wilcoxon p < 0.001). Relative to FRR the
  reduction is 81 % (S1), 76 % (S2), 63 % (S3) and 94 % (S4); relative to L2 it is 48 %, 61 %,
  22 % and 85 %.
- Tenant A in S1: loss 10.4 % with FRR vs 1.15 % with RAPP; SLA-violation share 46 % vs 15 %.
- Loss causes: the baselines lose mostly to VNF overflow (pods not ready yet) and link overflow.
  RAPP's VNF overflow loss is close to zero because pods are pre-scaled before traffic moves.
- N-1 split (figure 16): on N-1-feasible links RAPP's loss is about 0.1 % (S1) and 0.35 % (S3),
  against 1.3–1.6 % for L2 and 6–7 % for FRR. The residual S3 loss comes from infeasible links.
- Ablations: removing K8s pre-scaling hurts most (S1 2.52 %, S4 2.56 %). Removing the predictor
  matters mainly for flapping (S4 0.83 % vs 0.38 %) and brownouts. Removing the Δu penalty keeps
  loss the same but triples churn (S1 81 vs 24 Gb moved). Chance tightening has no measurable
  effect at this load. An oracle predictor is no better than the trained one.
- Predictor (held-out): ROC-AUC 0.904, PR-AUC 0.740, Brier 0.017, 3.3 false alarms per link-hour.
  It detects 98 % of degradation→cut events (median lead 12.7 s) and 92 % of flaps (12.5 s), but
  only 4 % of sudden cuts, which by construction give no warning.
- Robustness: adding logit noise with σ up to 3 raises RAPP loss by under 0.1 percentage points.
- Overhead: failure-free replica-seconds +8 % over HPA alone (11,508 vs 10,644); churn 17 Gb vs
  12 Gb for L2; MPC solve time 2.6 ms mean, 7.3 ms worst p95, against a 500 ms control period.

## 9. Reproducing

```
pip install numpy scipy scikit-learn networkx matplotlib pandas
python run_all.py --quick      # smoke test
python run_all.py              # full experiment
```

## 10. Version 2: improvements to RAPP (RAPP+)

Run with `python run_v2.py` (same 30 paired seeds as section 7, so every row pairs with the
original runs). Code: `src/sim.py` (flags `ws`, `prio`, `n1`, `ps`), `src/mpc.py` (N-1 term),
`src/bound.py` (capacity estimate), `src/plots_v2.py` (figures 17-22, `results/tables/v2_*`).
The original methods were re-run and reproduce the version-1 numbers exactly.

### 10.1 What was added

| Name | What it does |
|---|---|
| **Warm standby (WS)** | Every 0.5 s, for every link carrying tenant traffic, compute the pod demand at each site if that link failed and FRR moved its traffic to the backup list. Keep enough ready replicas for the worst such contingency (margin 1.1). Pods are then already up when an unpredicted cut happens. |
| **Tenant priority (prio)** | Strict priority at congested links and at the shared FW+DPI pool: A first, then B, then C and background traffic. Loss that cannot be avoided falls on best-effort traffic first. Background loss is now measured, so any shift of loss is visible. |
| **N-1 MPC term (N1)** | An extra cost for each single-link contingency: the post-failure utilisation (proportional head-end redistribution, IGP-rerouted background) above 0.95 is penalised, so the everyday split is chosen to survive any single cut. Gradient checked against finite differences. |
| **FRR-PS** (stronger baseline) | FRR + the same predictor + pre-scaling of the FRR backup site, but no MPC. Tests whether pre-scaling alone explains RAPP's gain. |
| **FRR-prio, L2-prio** (fairer baselines) | The baselines with the same priority data plane. |
| **Load sweep** | Tenant demand × 1.0, 1.15, 1.3 (S1, S3, 15 seeds) to test chance tightening where forecast error matters. |
| **Capacity estimate** | For every 1 s of each event, an LP finds the least congestion (tenant + background) any split over the candidate lists could achieve with perfect knowledge. |

RAPP+ = RAPP + WS + prio. RAPP+N1 = RAPP+ with the N-1 term.

A preliminary LP check showed that the four links without N-1 headroom stay overloaded
(102-105 %) even with 60 candidate paths per tenant and a 5× stretch bound: the shortage is a
cut in the topology, so more path diversity cannot help.

### 10.2 Results (event-window loss %, mean of 30 paired seeds)

| Scenario | FRR | FRR-PS | L2 | L2-prio | RAPP | RAPP+ |
|---|---|---|---|---|---|---|
| S1 degradation→cut | 6.18 | 2.86 | 2.19 | 1.94 | 1.14 | 0.92 |
| S2 brownout | 1.91 | 1.21 | 1.17 | 1.12 | 0.45 | 0.43 |
| S3 sudden cut | 11.05 | 7.85 | 5.15 | 4.22 | 4.04 | 3.00 |
| S4 flapping | 6.27 | 1.07 | 2.46 | 2.33 | 0.38 | 0.34 |
| S5 failure-free | 0.081 | 0.058 | 0.109 | 0.109 | 0.051 | 0.051 |

Tenant A (critical) loss, RAPP → RAPP+: S1 1.15 → 0.14 %, S2 0.24 → 0.13 %, S3 4.23 → 0.16 %,
S4 0.39 → 0.10 %. Priority-weighted loss in S3: 4.17 → 0.74 %.

Single pooled figure (mean over the four failure scenarios, 95 % bootstrap CI over seeds):

| | vs FRR | vs FRR-PS | vs L2 |
|---|---|---|---|
| RAPP | 76.3 % [71.6, 81.2] | 53.7 % [46.0, 61.6] | 45.2 % [37.2, 54.1] |
| RAPP+ | 81.5 % [77.9, 85.4] | 63.9 % [57.8, 70.3] | 57.2 % [50.8, 64.2] |

### 10.3 What each improvement actually did

- **Warm standby** removes most of the remaining pod-related loss on unpredicted cuts. On S3 events with N-1 headroom, loss fell from 0.35 % to 0.12 % (VNF overflow 2.8 → 0.5 Gb). Elsewhere it changes little, because predicted events were already pre-scaled.
- **Priority** protects tenant A almost completely (0.1-0.16 % in every scenario). The all-tenant loss also falls (S3 4.04 → 3.00 %), but this is mostly loss moved onto background traffic: total congestion including background is unchanged (S3 76.2 Gb either way). It redistributes loss; it does not remove it.
- **N-1 MPC term**: no loss reduction in any scenario, 1.8× the traffic churn (31 vs 17 Gb in S5) and 2.6× the solve time (6.3 vs 2.4 ms). With the FRR floor and a 0.5 s re-solve, links with headroom already lose nothing to congestion, so planning for the cut in advance has nothing left to fix. Not recommended.
- **FRR-PS** confirms that the MPC matters: pre-scaling alone halves FRR's loss, but RAPP is still 54 % lower and RAPP+ 64 % lower (Wilcoxon p < 0.001 in S1-S4).
- **Load sweep**: chance tightening still has no measurable effect at 115 % and 130 % load (RAPP vs RAPP-noTight within 0.04 pp). RAPP+ remains best at 130 % (S3: 7.6 % vs FRR 26.5 %, L2 11.9 %).
- **Capacity estimate**: on links without N-1 headroom, RAPP's congestion loss including background is 0.95-0.97× the LP estimate in S1 and S3 (FRR 1.05-1.12×, OSPF 1.06-1.16×, THR 1.27-1.32×). RAPP falling slightly below the estimate reflects its 1 s granularity, so it is an estimate rather than a strict bound. The conclusion is that RAPP is at the capacity limit there: the remaining loss can only be shifted (priority) or removed with more capacity, not by better control.

### 10.4 Costs

Failure-free replica-seconds: FRR 10,644; RAPP 11,508 (+8 %); RAPP+ 12,734 (+20 %), all of the
extra from warm standby. Tenant A p95 delay 31.1 ms vs 31.2 ms (RAPP) and 28.9 ms (FRR);
churn 17 Gb (unchanged); MPC solve 2.4 ms mean.

### 10.5 What if containers started faster? (`run_podstart.py`, figure 23)

Pod start-up was varied from 3-8 s (cached image) to 1-2 s, 0.2-0.5 s (snapshot restore / paused
pods) and 0.05-0.1 s (near-instant), S1 and S3, 15 paired seeds.

- Faster pods barely help the baselines. With near-instant pods, FRR still loses 5.1 % (S1) and
  6.8 % (S3) on links with headroom, against 5.7 % and 7.6 % today; its VNF overflow only drops
  from 53 to 45 Gb (S1). The standard autoscaler needs 15-45 s to notice the extra load (15 s sync,
  30 s averaging window, CPU metric capped at 100 %), so start-up time is not its bottleneck.
- For RAPP, faster pods substitute for warm standby. On sudden cuts with headroom, RAPP without
  standby goes from 0.38 % (3-8 s) to 0.08 % (0.05-0.1 s), below RAPP+WS with today's 3-8 s
  start-up in the same runs (0.16 %), while using about 9 % fewer replica-seconds.
- On links without headroom nothing changes: that loss is link congestion, not container readiness.

## 11. Version 3: robustness studies (`run_v3.py`, `src/scaling.py`, `src/shift_pred.py`, figure 25)

- **Second topology (NSFNET, 14 nodes / 21 links, `RAPP_TOPO=nsfnet`).** Tenants SEA->PRI, PAL->CPK, HOU->ANN; sites SLC, BOU, LIN, CHA, PIT, ATL. All ten event links are N-1 feasible (0.31-0.43). Abilene-trained predictor reused. Pooled S1-S4 reduction of RAPP+: 98.4 % vs FRR [98.2, 98.5], 86.0 % vs L2, 91.9 % vs FRR-PS. No link overflow for any method; FRR loses 52.5 Gb/run to pool overflow, RAPP+ 0.1 Gb. Replica-seconds +14.4 % (RAPP), +34.8 % (RAPP+) vs FRR.
- **Stateful functions.** Traffic moved to another site loses T_s seconds of sessions (post-hoc from `site_moved_win`). At T_s = 2 s RAPP+ is 76.0 % below FRR [73.2, 78.9], 53.1 % below L2, 64.0 % below FRR-PS; tenant A 1.1-2.4 %. Failure-free: RAPP 0.26 % vs FRR 0.081 % at 2 s (RAPP's noise-driven moves).
- **Unseen failure profiles (S1).** Predictor detection: trained 97 % (lead 12.1 s), fast 87 % (4.2 s), faint 8 %. RAPP+ loss reduction vs FRR: 84.2 % (fast), 84.6 % (faint); vs L2 55.6 / 55.0 %; vs FRR-PS 68.9 / 78.4 %.
- **Solve-time scaling (Waxman graphs).** <60 ms up to 100 nodes/10 tenants or 60 nodes/30 tenants; 431 ms mean (485 ms p95) at 100 nodes/100 tenants.
