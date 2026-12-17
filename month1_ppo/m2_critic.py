"""
Mission 2: Add a critic (a value-function baseline).

    uv run python check.py m2
    uv run python m2_critic.py --seed 0          # with baseline
    uv run python m2_critic.py --seed 0 --no-baseline
    uv run python plot.py runs/m2_*  runs/m1_*   # compare

Same REINFORCE as Mission 1, but each log-prob is weighted by an ADVANTAGE,
A_t = G_t - V(s_t): how much better this action did than expected from here.
Subtracting a baseline doesn't change the expected gradient, but it can cut the
variance a lot. You'll see it as smoother, more reliable curves.

You implement:
  1. value_loss()          regress V(s_t) onto the reward-to-go
  2. compute_advantages()  G - V, optionally normalised
"""
import argparse

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

from common import VIDEOS, Logger, record_video, seed_everything
from m1_reinforce import collect_batch, mlp, policy_gradient_loss


# ============================================================================ YOUR CODE
def value_loss(values: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """
    values:  V(s_t) predicted by the critic, shape [B], requires grad.
    returns: reward-to-go targets G_t, shape [B], no grad.
    Return the mean squared error (a scalar).
    """
    # TODO(m2)
    raise NotImplementedError("Mission 2: value_loss")


def compute_advantages(returns: torch.Tensor, values: torch.Tensor, normalize: bool) -> torch.Tensor:
    """
    returns: G_t, shape [B].   values: V(s_t), shape [B] (may require grad!).
    Return A_t = G_t - V(s_t), with NO gradient flowing into the critic through it.
    If normalize: shift and scale A to mean 0, std 1 (add 1e-8 to the std).

    Question for your notebook: why must the gradient not flow into V here?
    """
    # TODO(m2)
    raise NotImplementedError("Mission 2: compute_advantages")


# ============================================================================ scaffold
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--batch-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--vf-lr", type=float, default=1e-3)
    p.add_argument("--vf-iters", type=int, default=40, help="critic gradient steps per batch")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--no-baseline", action="store_true", help="weights = G (i.e. Mission 1)")
    p.add_argument("--no-adv-norm", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed)
    env = gym.make(args.env)
    env.reset(seed=args.seed)
    n_obs = env.observation_space.shape[0]
    policy, critic = mlp(n_obs, env.action_space.n), mlp(n_obs, 1)
    pi_opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    vf_opt = torch.optim.Adam(critic.parameters(), lr=args.vf_lr)
    tag = "nobaseline" if args.no_baseline else "critic"
    log = Logger(f"m2_{tag}_{args.env}_s{args.seed}", vars(args))

    step = 0
    for it in range(args.iters):
        obs, acts, returns, ep_returns = collect_batch(env, policy, args.batch_steps, args.gamma)

        # --- policy step
        values = critic(obs).squeeze(-1)
        if args.no_baseline:
            weights = returns
        else:
            weights = compute_advantages(returns, values, normalize=not args.no_adv_norm)
        logp = Categorical(logits=policy(obs)).log_prob(acts)
        pi_loss = policy_gradient_loss(logp, weights)
        pi_opt.zero_grad()
        pi_loss.backward()
        pi_opt.step()

        # --- critic steps (fit V to this batch's returns)
        for _ in range(args.vf_iters):
            v_loss = value_loss(critic(obs).squeeze(-1), returns)
            vf_opt.zero_grad()
            v_loss.backward()
            vf_opt.step()

        step += len(obs)
        log.log(iter=it, global_step=step, episode_return=float(np.mean(ep_returns)),
                episodes=len(ep_returns), pi_loss=pi_loss.item(), v_loss=v_loss.item(),
                weight_std=weights.std().item())

    def act(o):
        return policy(torch.as_tensor(o, dtype=torch.float32)).argmax().item()

    record_video(args.env, act, VIDEOS / f"m2_{tag}_{args.env}.mp4", max_steps=500)


if __name__ == "__main__":
    main()
