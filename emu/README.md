# Emulation check

Replays simulator runs on a packet-level emulation of Abilene built from Linux network namespaces.
No root access is needed; the whole run lives in an unprivileged user, network and mount namespace.

What is real:
- Linux kernel SRv6 routers: `seg6` encapsulation at the head-ends, End at transit hops, End.DT6 at sites and egress.
- Links: veth pairs shaped by netem (rate, delay, loss, 25-packet buffers).
- Link failures: the simulator's impairment realisation for the same seed is replayed on the links (netem loss and rate; a cut is 100% loss).
- Failure detection: BFD-like probing every 15 ms on every link (3 missed probes = down, 5 s hold-down), run by a separate process per router on a control channel with the link's delay, loss and cuts but no rate limit, as BFD is sent in a priority queue on real routers. The probe loss is also the packet-error telemetry the predictor sees.
- Background traffic follows IGP shortest paths, rerouted with OSPF timing.
- The controller runs the simulator's own RAPP code, fed with measured telemetry.

What is stood in for:
- Kubernetes pods are replicas in a per-site network-function host. Each replica adds service capacity only after the same start-up delay distribution as the simulator (3 to 8 s). The HPA, floors and forecasts reuse the simulator's pool logic.
- Traffic is scaled down: 1 simulated Gbps = 1 Mbit/s = 100 packets/s of 1250 bytes.

Run one case (about 2 to 3 minutes):

```
unshare -rnm --propagation private sh -c 'mount -t tmpfs none /run; \
  python3 emu/run_emu.py S1_degrade_cut 50000 RAPP results/emu/S1_50000_RAPP.json 86.9 212.8'
```

The last two arguments are the start and end of the emulated interval (s). The run starts 20 s before the onset of degradation. It ends 60 s after the cut for S1, and 120 s after the onset for S3.

`src/simwin.py` computes the simulator's loss on exactly the same windows for comparison.

All 20 runs of the paper (S1 seeds 50000 to 50004 and S3 seeds 52000 to 52004, FRR and RAPP) with their windows:

```
for sd in 50000 50001 50002 50003 50004; do emu/run_one.sh S1 $sd FRR; emu/run_one.sh S1 $sd RAPP; done
for sd in 52000 52001 52002 52003 52004; do emu/run_one.sh S3 $sd FRR; emu/run_one.sh S3 $sd RAPP; done
```

Results of these runs, with the simulator's loss on the same windows, are in `results/raw/runs_emulation.csv`.
Tested on Ubuntu 22.04 (kernel 6.x, Python 3.10, numpy 2.2, scikit-learn 1.7) with 4 CPUs and 3 GB of memory.
