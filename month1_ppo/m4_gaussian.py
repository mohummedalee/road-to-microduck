"""
Mission 4: Continuous actions.

    uv run python check.py m4
    uv run python m3_ppo.py --env Pendulum-v1      # ~1 min; target: return better than -250

CartPole picks one of 2 buttons. Pendulum, Hopper and the duck output real-valued
torques, one per joint. The standard choice is a diagonal Gaussian policy:
  a ~ Normal(mean(s), std)   independently per action dimension,
with the mean from the actor network and log_std a free learned parameter vector.

PPO needs two numbers per sample: log pi(a|s) and the entropy. You implement them
by hand (yes, torch.distributions does this, and check.py uses it to grade you).
"""
import math

import torch


def diag_gaussian_logp_entropy(mean: torch.Tensor, log_std: torch.Tensor, action: torch.Tensor):
    """
    mean, log_std, action: shape [B, act_dim].
    Return (logp, entropy), each shape [B]: the log-density of `action` and the
    entropy of the distribution, SUMMED over action dimensions (independent dims:
    densities multiply, so log-densities add).

    Per dimension, for x ~ N(mu, sigma^2):
      log p(x) = -0.5 * ((x - mu) / sigma)^2 - log(sigma) - 0.5 * log(2*pi)
      H        = log(sigma) + 0.5 * log(2*pi*e)

    Work in log_std, never in sigma = exp(log_std), wherever you can. Why?
    """
    # TODO(m4)
    raise NotImplementedError("Mission 4: diag_gaussian_logp_entropy")
