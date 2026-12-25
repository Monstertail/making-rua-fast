"""Nonstationary scan benchmark. Only the environment owns a World instance."""

import math
from bisect import bisect_right

import numpy as np

from .scheduler import SERVICE, TICK, launch, recheck
from .task import Mission, N

FIXED = ("serial", "eager", "jit", "revalidation")
POLICIES = FIXED + ("known", "online", "overlap")
# JIT is the previous fixed 352 ms arm lead. Other fixed leads are pilot candidates.
LEADS = (100, 200, 300, 400, 500, 600, 700, 800)
CANDIDATES = FIXED + tuple(f"jit{n}" for n in LEADS)


class World(Mission):
    """Three regimes in a shared physical clock. Request service is fixed at submission."""

    def __init__(self, seed):
        seed = int(seed)
        super().__init__(seed, 0)
        self.rate = -1  # explicitly nonstationary
        rng = np.random.default_rng([seed, 82905])

        def breaks():
            return [4 * int(rng.integers(600, 1151)), 4 * int(rng.integers(1550, 2151))]

        self.latency_breaks = breaks()
        self.rate_breaks = breaks()
        self.latencies = rng.permutation(
            [int(rng.integers(300, 401)), int(rng.integers(550, 701)), int(rng.integers(880, 1101))]
        ).tolist()
        self.rates = rng.permutation(
            [rng.uniform(0.02, 0.06), rng.uniform(0.12, 0.23), rng.uniform(0.42, 0.68)]
        ).tolist()
        for row in (0, 1):
            for a, b, rate in zip([0] + self.rate_breaks, self.rate_breaks + [120000], self.rates):
                t = a / 1000
                while True:
                    t += float(rng.exponential(1 / rate))
                    if t >= b / 1000:
                        break
                    self.flips[row].append(t)

    def latency(self, ms):
        return self.latencies[bisect_right(self.latency_breaks, ms)]

    def intensity(self, ms):
        return self.rates[bisect_right(self.rate_breaks, ms)]

    def metadata(self):
        return {
            "latency_breaks_ms": self.latency_breaks,
            "rate_breaks_ms": self.rate_breaks,
            "mean_latency_ms": self.latencies,
            "swaps_per_second": self.rates,
        }


class Agent:
    """Cold-start policy. No seed, regime, request service floor, flip times or calibration traces."""

    def __init__(self, policy, deadline_ms, check_ms):
        if policy not in POLICIES + CANDIDATES:
            raise ValueError(policy)
        self.policy = policy
        self.deadline = deadline_ms
        self.cost = check_ms
        self.times = []
        self.mean = None
        self.pairs = self.changes = self.exposure = 0.0
        self.last_time = 0
        self.panel = [None, None]

    def observe(self, i, t_ms, label):
        if t_ms < self.last_time:
            raise ValueError("Out-of-order observation")
        dt = t_ms - self.last_time
        decay = math.exp(-dt / (4 * SERVICE))
        self.last_time = t_ms
        self.pairs *= decay
        self.changes *= decay
        self.exposure *= decay
        before = self.panel[i % 2]
        if before and t_ms > before[0]:
            self.pairs += 1
            self.changes += int(label != before[1])
            self.exposure += (t_ms - before[0]) / 1000
        self.panel[i % 2] = (t_ms, label)

    def reply(self, delay):
        self.times.append(delay)
        self.mean = delay if self.mean is None else 0.65 * delay + 0.35 * self.mean

    def estimate(self):
        # Even numbers of flips are invisible. Invert P(odd) for the mean
        # sampled gap, with a finite-sample cap for saturation at probability 1/2.
        if not self.pairs:
            return None
        frac = self.changes / self.pairs
        return -math.log(max(1 - 2 * frac, 1 / (1 + 2 * self.pairs))) * self.pairs / (2 * self.exposure)

    def decide(self, i, obs, now, known=None):
        if self.mean is None:
            raise ValueError("Cannot dispatch before model reply")
        if (self.policy == "known") != (known is not None):
            raise ValueError("Unexpected privileged input")
        p = self.policy
        if p not in ("known", "online"):
            checked = p in ("revalidation", "overlap")
            offset = 0
            if p == "serial":
                offset = -1
            if p.startswith("jit"):
                lead = 352 if p == "jit" else int(p[3:])
                offset = max(0, SERVICE - lead)
            return checked, offset, {}
        rem = N - i
        lat, rate = known if known is not None else (self.mean, self.estimate())
        c, d = self.cost, self.deadline
        age = now - obs
        if rate is None:
            # On the very first request pay for one observation pair only
            # if it both shortens effective age and leaves time for the motion.
            check = age > c and now + SERVICE + c <= d
        else:
            check = bool(recheck("adaptive", age, now, rem, lat, rate, d, c))
        if known is not None:
            offset = launch("adaptive", check, lat, rate, d, c, now, rem)
        else:
            # No pre-calibrated latency quantile. Use the recent upper envelope
            # under time pressure and a smoothed mean when slack permits.
            service = SERVICE + int(check) * c
            slack = d - now - service - (rem - 1) * max(SERVICE, lat)
            lead = max(self.times[-4:]) if slack <= lat else lat
            offset = max(0, service - TICK * math.ceil(lead / TICK))
        return (
            bool(check),
            int(offset),
            {
                "latency_ms": lat,
                "rate": rate,
                "pairs": self.pairs,
                "lead_ms": SERVICE + int(check) * c - offset,
            },
        )
