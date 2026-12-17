"""
Mission 5: Hopper.

    uv run python check.py m5
    uv run python m3_ppo.py --env Hopper-v5                    # ~5 min on an M1; target > 1500
    uv run python m3_ppo.py --env Hopper-v5 --backwards        # the reward hack

Two pieces:

1. RunningMeanStd. Hopper's observations mix joint angles (~0.1) with velocities
   (~10). Networks learn badly on unscaled inputs, so we standardise each obs
   dimension with a running mean/var estimated from everything seen so far. The
   duck's policy does the same, and its stats ship inside the policy file.

2. BackwardsReward. Hopper-v5's reward is
     forward_reward (x-velocity) + healthy_reward (alive bonus) - ctrl_cost.
   Flip the forward term so the agent is paid to hop BACKWARDS, and leave the
   rest alone. Then watch what it actually does. If it finds a loophole, that's
   a feature of this mission, not a bug.
"""
import gymnasium as gym
import torch
import torch.nn as nn


class RunningMeanStd(nn.Module):
    """Per-dimension running mean and variance. Buffers (not parameters) so they're
    saved in the state_dict but never touched by the optimiser."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """
        x: a batch of observations, shape [B, dim].
        Merge the batch's mean/var/count into the running ones IN PLACE, so that
        afterwards self.mean / self.var equal the mean / (population) variance of
        every sample seen so far.

        You can't keep all the data, so combine two sets of statistics directly
        (the parallel algorithm of Chan et al.). With delta = batch_mean - mean and
        tot = count + batch_count:
          new_mean = mean + delta * batch_count / tot
          M2       = var * count + batch_var * batch_count + delta^2 * count * batch_count / tot
          new_var  = M2 / tot
        Use the population variance for batch_var (unbiased=False).
        Write with self.mean.copy_(...) etc. so the buffers stay the same tensors.
        """
        # TODO(m5)
        raise NotImplementedError("Mission 5: RunningMeanStd.update")


class BackwardsReward(gym.Wrapper):
    """Pays Hopper for moving in -x instead of +x.

    Hopper-v5's step() info dict holds the reward terms separately, e.g.
    info["reward_forward"], info["reward_survive"], info["reward_ctrl"] (print one to see).
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # TODO(m5): return the same tuple, with the forward term's sign flipped.
        raise NotImplementedError("Mission 5: BackwardsReward.step")
        return obs, reward, terminated, truncated, info
