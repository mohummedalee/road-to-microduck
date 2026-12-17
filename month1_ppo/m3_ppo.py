"""
Mission 3: PPO.   (Missions 4 and 5 reuse this file. Their code lives in m4_*.py / m5_*.py.)

    uv run python check.py m3
    uv run python m3_ppo.py                         # CartPole, about 1 min
    uv run python m3_ppo.py --env Pendulum-v1       # Mission 4
    uv run python m3_ppo.py --env Hopper-v5         # Mission 5
    uv run python m3_ppo.py --env Hopper-v5 --watch runs/<run>/agent.pt   # re-record a video

PPO = Mission 2's actor-critic plus three ideas:
  1. GAE: a smarter advantage estimate that trades bias for variance with one knob, lambda.
  2. A clipped surrogate objective: reuse each batch for several epochs of
     minibatch updates without the policy running away from the data that produced it.
  3. Parallel envs + fixed-length rollouts instead of whole episodes.

You implement compute_gae() and ppo_policy_loss(). Everything below the scaffold
line is yours to read (and the boss fight will have you poking at it).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
import gymnasium as gym

from common import VIDEOS, Logger, finished_returns, make_vec_env, record_video, seed_everything
from m4_gaussian import diag_gaussian_logp_entropy
from m5_hopper import BackwardsReward, RunningMeanStd


# ============================================================================ YOUR CODE
def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """
    Generalised Advantage Estimation. All inputs are time-major tensors, shape [T, N]
    (T rollout steps, N parallel envs), except last_value which is [N]:

      rewards[t]   reward received after acting at step t
      values[t]    V(s_t), the critic's estimate at step t
      dones[t]     1.0 if the episode ENDED at step t (so s_{t+1} is from a new episode)
      last_value   V(s_T), the critic's estimate of the state after the final step

    Definitions (with V(s_T) = last_value):
      delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
      A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}       (A_T = 0)

    Return (advantages, returns), both [T, N], where returns = advantages + values
    (the critic's regression target).

    Sanity checks you can do in your head: lam=0 gives one-step TD; lam=1 gives
    Monte-Carlo return minus V. Why does (1 - done_t) appear in BOTH places?
    """
    # TODO(m3)
    raise NotImplementedError("Mission 3: compute_gae")


def ppo_policy_loss(new_logp, old_logp, adv, clip_coef):
    """
    new_logp:  log pi_theta(a|s) under the CURRENT params, shape [B], requires grad
    old_logp:  log pi_old(a|s) recorded at rollout time, shape [B], no grad
    adv:       advantages, shape [B]
    clip_coef: epsilon, typically 0.2

    ratio  = pi_theta / pi_old   (compute it from the log-probs)
    L_clip = mean over batch of  min( ratio * A,  clip(ratio, 1-eps, 1+eps) * A )

    Return the scalar LOSS (so: -L_clip).

    Think about the four cases (A>0 or A<0, ratio above or below the band): in which
    of them is the gradient zero, and why is that exactly what you want?
    """
    # TODO(m3)
    raise NotImplementedError("Mission 3: ppo_policy_loss")


# ============================================================================ scaffold
PRESETS = {
    "CartPole-v1": dict(total_steps=100_000, num_envs=4, num_steps=128, lr=2.5e-4, epochs=4,
                        minibatches=4, gamma=0.99, gae_lambda=0.95, ent_coef=0.01,
                        norm_obs=False, norm_reward=False),
    "Pendulum-v1": dict(total_steps=300_000, num_envs=4, num_steps=512, lr=1e-3, epochs=10,
                        minibatches=32, gamma=0.9, gae_lambda=0.95, ent_coef=0.0,
                        norm_obs=False, norm_reward=True),
    "Hopper-v5":   dict(total_steps=1_000_000, num_envs=4, num_steps=512, lr=3e-4, epochs=10,
                        minibatches=32, gamma=0.99, gae_lambda=0.95, ent_coef=0.0,
                        norm_obs=True, norm_reward=True),
}
DEFAULTS = dict(clip_coef=0.2, vf_coef=0.5, max_grad_norm=0.5, adv_norm=True, anneal_lr=True)


def layer(i, o, std=np.sqrt(2)):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


def mlp(i, o, out_std):
    return nn.Sequential(layer(i, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, o, out_std))


class Agent(nn.Module):
    """Separate actor and critic MLPs. Networks see NORMALISED observations; call
    agent.normalize(raw_obs) first (it's the identity unless norm_obs is on)."""

    def __init__(self, obs_dim, action_space, norm_obs):
        super().__init__()
        self.discrete = isinstance(action_space, gym.spaces.Discrete)
        self.critic = mlp(obs_dim, 1, out_std=1.0)
        if self.discrete:
            self.actor = mlp(obs_dim, action_space.n, out_std=0.01)
        else:
            act_dim = action_space.shape[0]
            self.actor = mlp(obs_dim, act_dim, out_std=0.01)          # outputs the mean
            self.log_std = nn.Parameter(torch.zeros(act_dim))          # state-independent std
        self.obs_rms = RunningMeanStd(obs_dim) if norm_obs else None

    def normalize(self, obs):
        if self.obs_rms is None:
            return obs
        return ((obs - self.obs_rms.mean) / torch.sqrt(self.obs_rms.var + 1e-8)).clamp(-10, 10)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def act(self, obs, action=None):
        """Sample (or score a given) action. Returns action, log_prob, entropy, value."""
        if self.discrete:
            dist = Categorical(logits=self.actor(obs))
            if action is None:
                action = dist.sample()
            logp, ent = dist.log_prob(action), dist.entropy()
        else:
            mean = self.actor(obs)
            log_std = self.log_std.expand_as(mean)
            if action is None:
                action = mean + log_std.exp() * torch.randn_like(mean)
            logp, ent = diag_gaussian_logp_entropy(mean, log_std, action)
        return action, logp, ent, self.value(obs)

    @torch.no_grad()
    def greedy(self, raw_obs):
        """Deterministic action for videos: argmax / the Gaussian mean."""
        out = self.actor(self.normalize(torch.as_tensor(raw_obs, dtype=torch.float32)))
        return out.argmax(-1).item() if self.discrete else out.numpy()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="label for this run (shows in runs/ and plots)")
    p.add_argument("--backwards", action="store_true", help="Mission 5: reward hopping backwards")
    p.add_argument("--watch", default=None, help="path to agent.pt: just record a video")
    # Any hyperparameter can be overridden; unset ones come from PRESETS / DEFAULTS.
    for k, v in {**PRESETS["Hopper-v5"], **DEFAULTS}.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                           metavar="BOOL")
        else:
            p.add_argument(flag, type=type(v), default=None)
    args = p.parse_args()
    cfg = {**DEFAULTS, **PRESETS.get(args.env, PRESETS["Hopper-v5"])}
    cfg.update({k: v for k, v in vars(args).items() if v is not None})
    return cfg


def train(cfg):
    seed_everything(cfg["seed"])
    wrap = BackwardsReward if cfg["backwards"] else None
    envs = make_vec_env(cfg["env"], cfg["num_envs"], wrap=wrap,
                        normalize_reward=cfg["norm_reward"], gamma=cfg["gamma"])
    obs_dim = envs.single_observation_space.shape[0]
    agent = Agent(obs_dim, envs.single_action_space, cfg["norm_obs"])
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1e-5)

    name = f"m3_ppo_{cfg['env']}{'_back' if cfg['backwards'] else ''}{'_' + cfg['tag'] if cfg['tag'] else ''}_s{cfg['seed']}"
    log = Logger(name, cfg)

    T, N = cfg["num_steps"], cfg["num_envs"]
    batch = T * N
    mb_size = batch // cfg["minibatches"]
    iters = cfg["total_steps"] // batch
    act_shape = envs.single_action_space.shape

    obs_buf = torch.zeros(T, N, obs_dim)
    act_buf = torch.zeros((T, N) + act_shape, dtype=torch.long if agent.discrete else torch.float32)
    logp_buf, rew_buf, done_buf, val_buf = (torch.zeros(T, N) for _ in range(4))

    raw_obs, _ = envs.reset(seed=cfg["seed"])
    step = 0
    for it in range(iters):
        if cfg["anneal_lr"]:
            opt.param_groups[0]["lr"] = cfg["lr"] * (1 - it / iters)

        # ---------------------------------------------------------------- rollout
        ep_returns = []
        for t in range(T):
            o = torch.as_tensor(raw_obs, dtype=torch.float32)
            if agent.obs_rms is not None:
                agent.obs_rms.update(o)
            o = agent.normalize(o)
            with torch.no_grad():
                a, logp, _, v = agent.act(o)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = o, a, logp, v
            raw_obs, r, term, trunc, info = envs.step(a.numpy())
            # NOTE: truncation (time limit) is treated like termination here. That's a
            # common simplification. Fixing it is a stretch goal in the README.
            rew_buf[t] = torch.as_tensor(r, dtype=torch.float32)
            done_buf[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            ep_returns += finished_returns(info)
        step += batch

        with torch.no_grad():
            o = agent.normalize(torch.as_tensor(raw_obs, dtype=torch.float32))
            last_value = agent.value(o)
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, last_value, cfg["gamma"], cfg["gae_lambda"])

        # ---------------------------------------------------------------- update
        b_obs, b_act = obs_buf.reshape(batch, obs_dim), act_buf.reshape((batch,) + act_shape)
        b_logp, b_adv, b_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        kls, clipfracs = [], []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(batch)
            for start in range(0, batch, mb_size):
                mb = perm[start:start + mb_size]
                _, new_logp, ent, new_v = agent.act(b_obs[mb], b_act[mb])
                mb_adv = b_adv[mb]
                if cfg["adv_norm"]:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = ppo_policy_loss(new_logp, b_logp[mb], mb_adv, cfg["clip_coef"])
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                loss = pg_loss - cfg["ent_coef"] * ent.mean() + cfg["vf_coef"] * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    logratio = new_logp - b_logp[mb]
                    kls.append(((logratio.exp() - 1) - logratio).mean().item())
                    clipfracs.append(((logratio.exp() - 1).abs() > cfg["clip_coef"]).float().mean().item())

        explained_var = 1 - (b_ret - val_buf.reshape(-1)).var() / (b_ret.var() + 1e-8)
        log.log(iter=it, global_step=step,
                episode_return=float(np.mean(ep_returns)) if ep_returns else float("nan"),
                pg_loss=pg_loss.item(), v_loss=v_loss.item(), entropy=ent.mean().item(),
                approx_kl=float(np.mean(kls)), clipfrac=float(np.mean(clipfracs)),
                explained_var=explained_var.item())

    torch.save({"cfg": cfg, "obs_dim": obs_dim, "state_dict": agent.state_dict()}, log.dir / "agent.pt")
    record_video(cfg["env"], agent.greedy, VIDEOS / f"{name}.mp4", wrap=wrap)
    print(f"saved: {log.dir / 'agent.pt'}")


def watch(cfg):
    ckpt = torch.load(cfg["watch"], weights_only=False)
    c = ckpt["cfg"]
    env = gym.make(c["env"])
    agent = Agent(ckpt["obs_dim"], env.action_space, c["norm_obs"])
    agent.load_state_dict(ckpt["state_dict"])
    wrap = BackwardsReward if c["backwards"] else None
    out = VIDEOS / f"watch_{Path(cfg['watch']).parent.name}.mp4"
    record_video(c["env"], agent.greedy, out, wrap=wrap, seed=cfg["seed"])


if __name__ == "__main__":
    cfg = parse_args()
    watch(cfg) if cfg.get("watch") else train(cfg)
