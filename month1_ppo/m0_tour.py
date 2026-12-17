"""
Mission 0: Env tour. Nothing to implement.

    uv run python m0_tour.py

Prints what each env hands the agent and what it accepts back, scores a random
policy, and saves a video of the flailing to videos/. Answer the questions in
the README before moving on.
"""
import gymnasium as gym
import numpy as np

from common import VIDEOS, record_video

ENVS = ["CartPole-v1", "Pendulum-v1", "Hopper-v5"]


def describe(env_id):
    env = gym.make(env_id)
    obs, _ = env.reset(seed=0)
    print(f"\n=== {env_id} " + "=" * (60 - len(env_id)))
    print(f"observation_space: {env.observation_space}")
    print(f"action_space:      {env.action_space}")
    print(f"first obs:         {np.array2string(obs, precision=3, suppress_small=True)}")
    print(f"max episode steps: {env.spec.max_episode_steps}")

    returns, lengths = [], []
    for ep in range(20):
        env.reset(seed=ep)
        total, steps, done = 0.0, 0, False
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            total, steps, done = total + float(r), steps + 1, term or trunc
        returns.append(total)
        lengths.append(steps)
    print(f"random policy:     return {np.mean(returns):8.1f} ± {np.std(returns):.1f}   "
          f"length {np.mean(lengths):.0f}")
    env.close()

    sampler = gym.make(env_id).action_space
    record_video(env_id, lambda _obs: sampler.sample(), VIDEOS / f"m0_random_{env_id}.mp4", episodes=5)


if __name__ == "__main__":
    for env_id in ENVS:
        describe(env_id)
