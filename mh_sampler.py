"""Metropolis-Hastings Monte Carlo sampling for a one-dimensional posterior."""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Callable, Sequence

LogDensity = Callable[[float], float]


def metropolis_hastings(log_density: LogDensity, initial: float = 0.0, proposal_std: float = 1.0, samples: int = 5000, burn_in: int = 500, seed: int = 7) -> tuple[list[float], float]:
    if proposal_std <= 0 or samples < 1 or burn_in < 0: raise ValueError("proposal_std and samples must be positive; burn_in cannot be negative")
    rng = random.Random(seed); current = float(initial); current_log_density = log_density(current); accepted = 0; chain = []
    for step in range(samples + burn_in):
        proposal = current + rng.gauss(0.0, proposal_std); proposal_log_density = log_density(proposal)
        log_acceptance = proposal_log_density - current_log_density
        if log_acceptance >= 0 or math.log(rng.random()) < log_acceptance:
            current, current_log_density = proposal, proposal_log_density; accepted += 1
        if step >= burn_in: chain.append(current)
    return chain, accepted / (samples + burn_in)


def normal_log_density(mean: float, standard_deviation: float) -> LogDensity:
    if standard_deviation <= 0: raise ValueError("standard deviation must be positive")
    constant = -math.log(standard_deviation * math.sqrt(2 * math.pi))
    return lambda value: constant - 0.5 * ((value - mean) / standard_deviation) ** 2


def summarize(samples: Sequence[float]) -> dict[str, float]:
    if not samples: raise ValueError("samples must be non-empty")
    average = sum(samples) / len(samples); variance = sum((value - average) ** 2 for value in samples) / len(samples)
    ordered = sorted(samples); low = ordered[int(0.025 * (len(ordered) - 1))]; high = ordered[int(0.975 * (len(ordered) - 1))]
    return {"mean": average, "std": math.sqrt(variance), "q025": low, "q975": high}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--target-mean", type=float, default=3.0); parser.add_argument("--target-std", type=float, default=1.2); parser.add_argument("--proposal-std", type=float, default=1.0); parser.add_argument("--samples", type=int, default=5000); parser.add_argument("--burn-in", type=int, default=500)
    args = parser.parse_args(); samples, acceptance = metropolis_hastings(normal_log_density(args.target_mean, args.target_std), proposal_std=args.proposal_std, samples=args.samples, burn_in=args.burn_in); summary = summarize(samples)
    print(f"Samples: {len(samples)} | acceptance rate: {acceptance:.1%}")
    print(f"Posterior mean: {summary['mean']:.4f} | std: {summary['std']:.4f}")
    print(f"95% interval: [{summary['q025']:.4f}, {summary['q975']:.4f}]")
    return 0


if __name__ == "__main__": raise SystemExit(main())
