"""
Mission 1: REINFORCE on CartPole.

    uv run python check.py m1          # unit checks for your two functions
    uv run python m1_reinforce.py      # train (~20 s on an M1)

Target: average return climbs to ~500 (the cap). Expect it to be noisy and to
sometimes collapse and recover. That noise is what Missions 2 and 3 fix.

You implement:
  1. reward_to_go()           the per-step weights
  2. policy_gradient_loss()   the surrogate whose gradient is the policy gradient
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from common import VIDEOS, Logger, record_video, seed_everything
import gymnasium as gym


# ============================================================================ YOUR CODE
def reward_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """
    rewards: 1-D array of rewards for ONE episode, r_0 ... r_{T-1}.
    Return G with G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...  (to episode end).

    Why reward-to-go rather than the total episode return: an action can't affect
    rewards that came before it, so those terms only add noise to the gradient.

    Hint: walk backwards through time carrying one running number. O(T), not O(T^2).
    Return float32.
    """
    # TODO(m1)
    raise NotImplementedError("Mission 1: reward_to_go")


def policy_gradient_loss(logp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    logp:    log pi(a_t | s_t) for every step in the batch, shape [B], requires grad.
    weights: what each log-prob gets multiplied by, shape [B], no grad.
             (reward-to-go here; advantages in Mission 2.)

    Return a scalar whose gradient is the NEGATIVE policy-gradient estimate
    (optimizers minimise, and we want to go uphill).
    Average over the batch rather than summing, so the learning rate doesn't depend on batch size.
    """
    # TODO(m1)
    raise NotImplementedError("Mission 1: policy_gradient_loss")


# ============================================================================ scaffold
def mlp(inp, out, hidden=64):
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


def collect_batch(env, policy, batch_steps, gamma):
    """Play whole episodes until we have >= batch_steps transitions."""
    obs_buf, act_buf, weight_buf, ep_returns = [], [], [], []
    while len(obs_buf) < batch_steps:
        obs, _ = env.reset()
        rewards, done = [], False
        while not done:
            with torch.no_grad():
                logits = policy(torch.as_tensor(obs, dtype=torch.float32))
            a = Categorical(logits=logits).sample().item()
            obs_buf.append(obs)
            act_buf.append(a)
            obs, r, term, trunc, _ = env.step(a)
            rewards.append(r)
            done = term or trunc
        ep_returns.append(sum(rewards))
        weight_buf.extend(reward_to_go(np.array(rewards, dtype=np.float32), gamma))
    return (torch.as_tensor(np.array(obs_buf), dtype=torch.float32),
            torch.as_tensor(act_buf),
            torch.as_tensor(np.array(weight_buf), dtype=torch.float32),
            ep_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--batch-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed)
    env = gym.make(args.env)
    env.reset(seed=args.seed)
    policy = mlp(env.observation_space.shape[0], env.action_space.n)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    log = Logger(f"m1_reinforce_{args.env}_s{args.seed}", vars(args))

    step = 0
    for it in range(args.iters):
        obs, acts, weights, ep_returns = collect_batch(env, policy, args.batch_steps, args.gamma)
        logp = Categorical(logits=policy(obs)).log_prob(acts)
        loss = policy_gradient_loss(logp, weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += len(obs)
        log.log(iter=it, global_step=step, episode_return=float(np.mean(ep_returns)),
                episodes=len(ep_returns), loss=loss.item())

    def act(o):
        return policy(torch.as_tensor(o, dtype=torch.float32)).argmax().item()

    record_video(args.env, act, VIDEOS / f"m1_reinforce_{args.env}.mp4", max_steps=500)


if __name__ == "__main__":
    main()
