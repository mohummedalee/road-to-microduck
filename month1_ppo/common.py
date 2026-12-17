"""
Plumbing shared by every mission: envs, logging, videos, plots.

There's nothing to fill in here, but read it once. Knowing exactly what your
env wrappers do is half of debugging RL.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
import torch

HERE = Path(__file__).parent
RUNS = HERE / "runs"
VIDEOS = HERE / "videos"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- envs
def make_env(env_id, render=False, wrap=None, normalize_reward=False, gamma=0.99):
    """Returns a thunk that builds one env. Wrapper order matters:

    wrap (your reward hacks, Mission 5)
      -> RecordEpisodeStatistics   logs the return *as the agent is scored*, before scaling
      -> ClipAction                Gaussian samples are unbounded; the sim's ctrl range isn't
      -> NormalizeReward           divides rewards by a running std of the discounted return
    """

    def thunk():
        env = gym.make(env_id, render_mode="rgb_array" if render else None)
        if wrap is not None:
            env = wrap(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if isinstance(env.action_space, gym.spaces.Box):
            env = gym.wrappers.ClipAction(env)
        if normalize_reward:
            env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        return env

    return thunk


def make_vec_env(env_id, num_envs, **kw):
    """N copies of the env stepped in lockstep. SAME_STEP autoreset means: when an
    episode ends, step() already returns the first obs of the next episode."""
    return gym.vector.SyncVectorEnv(
        [make_env(env_id, **kw) for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def finished_returns(info) -> list[float]:
    """Episode returns that finished on this vector step (from RecordEpisodeStatistics)."""
    fi = info.get("final_info")
    if not fi or "episode" not in fi:
        return []
    return [float(r) for r, done in zip(fi["episode"]["r"], fi["_episode"]) if done]


# --------------------------------------------------------------------------- logging
class Logger:
    """Writes runs/<name>-<timestamp>/{config.json, progress.csv} and prints a line per log."""

    def __init__(self, name: str, config: dict):
        self.dir = RUNS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self._f = open(self.dir / "progress.csv", "w", newline="")
        self._w = None
        self._t0 = time.time()

    def log(self, **row):
        row = {"time_s": round(time.time() - self._t0, 1), **row}
        if self._w is None:
            self._w = csv.DictWriter(self._f, fieldnames=list(row))
            self._w.writeheader()
        self._w.writerow(row)
        self._f.flush()
        print("  ".join(f"{k}={_fmt(v)}" for k, v in row.items()), flush=True)


def _fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4g}"
    return str(v)


# --------------------------------------------------------------------------- videos
@torch.no_grad()
def record_video(env_id, act, path, max_steps=1000, seed=0, wrap=None, episodes=1, hold_s=0.5):
    """Roll out `act(obs) -> action` for `episodes` episodes back to back and save one mp4.
    The last frame of each episode is held for `hold_s` seconds so you can see how it ended.
    Returns the mean episode return."""
    env = make_env(env_id, render=True, wrap=wrap)()
    fps = min(env.metadata.get("render_fps", 30), 60)
    frames, totals = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        frames.append(env.render())
        total = 0.0
        for _ in range(max_steps):
            obs, r, term, trunc, _ = env.step(act(obs))
            total += float(r)
            frames.append(env.render())
            if term or trunc:
                break
        frames += [frames[-1]] * int(hold_s * fps)
        totals.append(total)
    env.close()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    mean = sum(totals) / len(totals)
    print(f"video: {path}  ({episodes} ep, {len(frames) / fps:.1f} s, mean return {mean:.1f})")
    return mean


# --------------------------------------------------------------------------- plots
def plot_runs(run_dirs, out, y="episode_return", smooth=10, labels=None):
    """Overlay learning curves from several runs/ folders. Runs sharing a label are
    drawn as mean ± min/max band (that's how seeds should be shown)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list] = {}
    for i, d in enumerate(run_dirs):
        d = Path(d)
        rows = list(csv.DictReader(open(d / "progress.csv")))
        xs = np.array([float(r["global_step"]) for r in rows])
        ys = np.array([float(r[y]) for r in rows])
        ys = _smooth(ys, smooth)
        label = labels[i] if labels else d.name.rsplit("-", 2)[0]
        groups.setdefault(label, []).append((xs, ys))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, curves in groups.items():
        n = min(len(c[0]) for c in curves)
        xs = curves[0][0][:n]
        Y = np.stack([c[1][:n] for c in curves])
        line = ax.plot(xs, np.nanmean(Y, 0), label=f"{label} (n={len(curves)})")[0]
        if len(curves) > 1:
            ax.fill_between(xs, np.nanmin(Y, 0), np.nanmax(Y, 0), alpha=0.2, color=line.get_color())
    ax.set_xlabel("env steps")
    ax.set_ylabel(y)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"plot: {out}")


def _smooth(ys, k):
    """Forward-fill NaNs (iterations where no episode finished), then moving average."""
    ys = ys.copy()
    for i in range(1, len(ys)):
        if math.isnan(ys[i]):
            ys[i] = ys[i - 1]
    if k <= 1:
        return ys
    out = np.full_like(ys, np.nan)
    for i in range(len(ys)):
        w = ys[max(0, i - k + 1) : i + 1]
        w = w[~np.isnan(w)]
        out[i] = w.mean() if len(w) else np.nan
    return out
