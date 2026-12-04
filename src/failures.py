"""
Failure / impairment generator.

Produces, for every physical link and every simulation step:
  up[t, l]      : 1 if the link is up, 0 if hard-down
  per[t, l]     : packet error rate (soft-failure symptom)
  capf[t, l]    : capacity factor (rate adaptation / LAG member loss)

Episode types (cf. soft vs hard failures [28],[54]; flapping [7],[29]):
  'degrade_cut' : progressive degradation (PER and capacity get worse with a
                  nonlinear escalation, as in the staged profile of [54]),
                  ending in a hard cut, repaired after 60-120 s.
  'brownout'    : the same degradation but no cut; it recovers.
  'sudden'      : hard cut with no precursor.
  'flap'        : the link goes down and up repeatedly, with weak PER bursts.
Background noise: short PER spikes on random links (false-alarm material).
"""
import numpy as np
from . import config as C

SCENARIOS = ["S1_degrade_cut", "S2_brownout", "S3_sudden_cut", "S4_flapping", "S5_failure_free"]
EPISODE_OF = {"S1_degrade_cut": "degrade_cut", "S2_brownout": "brownout",
              "S3_sudden_cut": "sudden", "S4_flapping": "flap", "S5_failure_free": None}


class Impairments:
    def __init__(self, n_links, n_steps):
        self.up = np.ones((n_steps, n_links), dtype=bool)
        self.per = np.full((n_steps, n_links), 1e-6)
        self.capf = np.ones((n_steps, n_links))
        self.events = []  # dicts: type, link, onset, cut, end


def _add_noise(imp, rng, n_steps, n_links):
    """Transient PER spikes: Poisson, one per ~90 s per link, 0.3-2 s, PER up to 2 %."""
    for l in range(n_links):
        t = rng.exponential(90.0)
        while t < n_steps * C.DT:
            dur = rng.uniform(0.3, 2.0)
            a, b = int(t / C.DT), int(min(n_steps, (t + dur) / C.DT))
            imp.per[a:b, l] = np.maximum(imp.per[a:b, l], rng.uniform(0.002, 0.02))
            t += dur + rng.exponential(90.0)
    # measurement-level jitter on PER
    imp.per *= np.exp(rng.normal(0, 0.15, imp.per.shape))


# degradation profile (overridable for the distribution-shift test)
PROFILE = dict(D=(20.0, 60.0), gamma=(1.5, 3.0), per_max=(0.02, 0.15), cap_drop=(0.2, 0.5))


def _degradation(imp, rng, l, onset, cut):
    """Fill a degradation ramp on link l between onset and (planned) end."""
    n_steps = imp.per.shape[0]
    D = rng.uniform(*PROFILE["D"])
    gamma = rng.uniform(*PROFILE["gamma"])
    per_max = rng.uniform(*PROFILE["per_max"])
    cap_drop = rng.uniform(*PROFILE["cap_drop"])
    a, b = int(onset / C.DT), min(n_steps, int((onset + D) / C.DT))
    x = np.linspace(0, 1, max(b - a, 1))
    sev = x ** gamma
    # brownout pulses in the middle phase (cf. [54])
    pulses = (rng.random(len(x)) < 0.02) * rng.uniform(0.5, 1.0, len(x))
    sev = np.clip(sev + pulses * x, 0, 1)
    imp.per[a:b, l] = np.maximum(imp.per[a:b, l], 1e-5 + per_max * sev)
    imp.capf[a:b, l] = np.minimum(imp.capf[a:b, l], 1 - cap_drop * sev)
    return onset + D, per_max, cap_drop


def generate(scenario, n_links, n_steps, rng, target_links, onset_range=(60.0, 120.0)):
    """One impairment realisation.

    target_links : candidate physical links for the main event (links on tenants' paths).
    """
    imp = Impairments(n_links, n_steps)
    _add_noise(imp, rng, n_steps, n_links)
    ep = EPISODE_OF[scenario] if scenario in EPISODE_OF else scenario
    if ep is None:
        return imp
    l = int(rng.choice(target_links))
    onset = rng.uniform(*onset_range)
    _episode(imp, rng, ep, l, onset)
    return imp


def _episode(imp, rng, ep, l, onset):
    n_steps = imp.per.shape[0]
    if ep in ("degrade_cut", "brownout"):
        end, per_max, cap_drop = _degradation(imp, rng, l, onset, None)
        if ep == "degrade_cut":
            rep = rng.uniform(60.0, 120.0)
            a, b = int(end / C.DT), min(n_steps, int((end + rep) / C.DT))
            imp.up[a:b, l] = False
            imp.events.append(dict(type=ep, link=l, onset=onset, cut=end, end=end + rep))
        else:
            hold = rng.uniform(5.0, 20.0)
            a = int(end / C.DT)
            b = min(n_steps, int((end + hold) / C.DT))
            imp.per[a:b, l] = np.maximum(imp.per[a:b, l], per_max)
            imp.capf[a:b, l] = np.minimum(imp.capf[a:b, l], 1 - cap_drop)
            imp.events.append(dict(type=ep, link=l, onset=onset, cut=None, end=end + hold))
    elif ep == "sudden":
        rep = rng.uniform(60.0, 120.0)
        a, b = int(onset / C.DT), min(n_steps, int((onset + rep) / C.DT))
        imp.up[a:b, l] = False
        imp.events.append(dict(type=ep, link=l, onset=onset, cut=onset, end=onset + rep))
    elif ep == "flap":
        t = onset
        stop = onset + rng.uniform(40.0, 70.0)
        first_cut = None
        # weak precursor: intermittent low PER bursts 10-20 s before
        pre = rng.uniform(10.0, 20.0)
        a, b = max(0, int((onset - pre) / C.DT)), int(onset / C.DT)
        mask = rng.random(b - a) < 0.15
        imp.per[a:b, l] = np.where(mask, np.maximum(imp.per[a:b, l], rng.uniform(0.002, 0.01)), imp.per[a:b, l])
        while t < stop:
            down = rng.uniform(0.5, 3.0)
            a, b = int(t / C.DT), min(n_steps, int((t + down) / C.DT))
            imp.up[a:b, l] = False
            first_cut = t if first_cut is None else first_cut
            up_time = rng.uniform(3.0, 8.0)
            a2, b2 = b, min(n_steps, int((t + down + up_time) / C.DT))
            imp.per[a2:b2, l] = np.maximum(imp.per[a2:b2, l], rng.uniform(0.001, 0.01))
            t += down + up_time
        imp.events.append(dict(type=ep, link=l, onset=onset - pre, cut=first_cut, end=stop))


def generate_training(n_links, n_steps, rng):
    """Training realisation: several mixed episodes on random links (no test seeds)."""
    imp = Impairments(n_links, n_steps)
    _add_noise(imp, rng, n_steps, n_links)
    t = rng.uniform(10, 40)
    types = ["degrade_cut", "degrade_cut", "brownout", "sudden", "flap"]
    busy_until = np.zeros(n_links)
    while t < n_steps * C.DT - 60:
        l = int(rng.integers(n_links))
        if busy_until[l] > t:
            t += 5
            continue
        ep = types[rng.integers(len(types))]
        _episode(imp, rng, ep, l, t)
        busy_until[l] = imp.events[-1]["end"] + 10
        t += rng.uniform(15, 50)
    return imp
