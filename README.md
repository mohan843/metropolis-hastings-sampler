# Metropolis-Hastings Sampler

A dependency-free probabilistic machine-learning mini-project implementing the Metropolis-Hastings Markov chain Monte Carlo algorithm. It samples from a one-dimensional target distribution, measures acceptance rate, and reports posterior summaries with a reproducible command-line interface.

## Overview

When a posterior distribution is difficult to sample directly, Metropolis-Hastings constructs a Markov chain whose long-run distribution matches the target. Each proposal is accepted according to the target-density ratio, so the sampler can explore distributions without requiring a closed-form sampler.

## Problem statement

Generate representative samples from a target posterior, remove initial burn-in states, and quantify the estimated mean, standard deviation, and central interval.

## Features

- Random-walk Metropolis-Hastings sampling.
- Configurable target normal distribution and proposal scale.
- Burn-in removal and seeded reproducibility.
- Acceptance-rate and posterior-interval diagnostics.
- CLI parameters, sample configuration, and unit tests.
- Standard library only.

## Technology stack

- Python 3.10+
- Probabilistic machine learning and Bayesian computation
- Markov chain Monte Carlo
- Metropolis-Hastings acceptance rule
- Python `random`, `math`, and `argparse`

## Installation

```bash
git clone https://github.com/mohan843/metropolis-hastings-sampler.git
cd metropolis-hastings-sampler
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Execution

```bash
python mh_sampler.py --target-mean 3.0 --target-std 1.2 --proposal-std 1.0 --samples 5000 --burn-in 500
```

## Sample output

```text
Samples: 5000 | acceptance rate: 75.0%
Posterior mean: 2.9745 | std: 1.1669
95% interval: [0.6747, 5.2762]
```

Exact values depend on the seed, proposal scale, and number of samples.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

The chain starts at an initial state and proposes a random-walk move. If the proposed state has higher log density, it is accepted. If it has lower density, it is accepted with probability `exp(proposed_log_density - current_log_density)`. Burn-in samples are discarded before computing summaries.

## Limitations and responsible use

MCMC estimates can be sensitive to proposal scale, autocorrelation, burn-in, and chain length. Acceptance rate alone does not prove convergence. Real Bayesian analyses should use trace inspection, multiple chains, effective sample size, and domain-appropriate model checks.

## Future improvements

- Add arbitrary user-defined log-density functions.
- Implement multiple chains and convergence diagnostics.
- Add autocorrelation and effective sample-size estimates.
- Support adaptive proposals and multivariate sampling.
- Add posterior predictive simulation and trace export.
