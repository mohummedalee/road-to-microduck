# Month 1: PPO from scratch

By the end of this folder, Hopper hops (forwards and then backwards) on PPO you wrote yourself,
and you can explain why each piece of it exists.

**How this works.** The plumbing (envs, logging, videos, plots) is written. The parts worth
understanding are `raise NotImplementedError` stubs with a docstring that tells you exactly
what to produce. For each mission: read, implement, run `check.py` until it's green,
then train and **watch the video**.

```
uv run python check.py m1     # ✓ / ✗ per function, with hints
uv run python plot.py runs/*  # learning curves -> plots/latest.png
open videos/                  # the real test
```

Total stubs: 9 functions, roughly 60 lines of code. Small on purpose: every line matters.

**Answer key, if you get really stuck:** [CleanRL's `ppo.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
and `ppo_continuous_action.py`. Give a stub at least 20 minutes of honest effort before you look.

---

## Mission 0: Env tour  ·  ~2 h incl. reading  ·  nothing to write

**Read first, in order:**
1. [Gymnasium: Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/): the `reset()` / `step()` loop, spaces, terminated vs truncated (~15 min)
2. [Spinning Up, Part 1: Key Concepts](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html): the vocabulary everything else uses (~45 min)
3. [Karpathy, "Pong from Pixels"](http://karpathy.github.io/2016/05/31/rl/): policy gradients, intuitively, as a lead-in to Mission 1 (~45 min)

```
uv run python m0_tour.py
```

Prints each env's observation and action spaces, scores a random policy, and saves videos to `videos/`.

**Answer in `NOTEBOOK.md`:**
- CartPole's action space is `Discrete(2)`, Hopper's is `Box(-1, 1, (3,))`. What kind of
  distribution must each policy output?
- Hopper's 11 observations mix angles and velocities. Look at the magnitudes. Why might a
  neural net struggle with that? (Mission 5 answers this.)
- Random CartPole scores ~20 and the cap is 500. Random Pendulum scores ~-1200. What's the best
  possible Pendulum score, and why is it negative?

---

## Mission 1: REINFORCE  ·  ~1–2 h  ·  `m1_reinforce.py`

**Read:** [Spinning Up, Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html),
up to and including "Don't Let the Past Distract You".

**Implement:**
1. `reward_to_go(rewards, gamma)`
2. `policy_gradient_loss(logp, weights)`

```
uv run python check.py m1
uv run python m1_reinforce.py --seed 0     # ~20 s
uv run python m1_reinforce.py --seed 1
uv run python m1_reinforce.py --seed 2
uv run python plot.py runs/m1_*
```

**You should see:** returns climb to 500, then at some point fall off a cliff and claw back.
Seeds disagree wildly.

**Think:** `policy_gradient_loss` doesn't measure anything. Its value isn't "how good the
policy is", and watching it go down means nothing. So what *is* it? (Hint: it only
exists for its gradient.)

---

## Mission 2: Add a critic  ·  ~1 h  ·  `m2_critic.py`

**Read:** Spinning Up Part 3, "Baselines in Policy Gradients" and "Other Forms of the Policy Gradient".

**Implement:**
1. `value_loss(values, returns)`
2. `compute_advantages(returns, values, normalize)`

```
uv run python check.py m2
for s in 0 1 2; do uv run python m2_critic.py --seed $s; done
uv run python plot.py runs/m1_* runs/m2_*
```

**You should see:** the critic curves rise as fast as REINFORCE but *stay* at 500, with a much
tighter band across seeds. Same expected gradient, far less variance. That's the whole point.

**Think:** why must `compute_advantages` detach the values? What would the policy update
do to the critic if it didn't?

---

## Mission 3: PPO  ·  ~3–4 h  ·  `m3_ppo.py`

This is the main event. It's what trains the duck.

**Read:**
- [PPO paper](https://arxiv.org/abs/1707.06347), sections 3 and 5. Skip section 4.
- [GAE paper](https://arxiv.org/abs/1506.02438), sections 1–3. Equation 16 is what you're implementing.
- Then read the scaffold in `m3_ppo.py` top to bottom, especially `train()`. The rollout and
  update loops are where most real bugs live, so know them.

**Implement:**
1. `compute_gae(rewards, values, dones, last_value, gamma, lam)`
2. `ppo_policy_loss(new_logp, old_logp, adv, clip_coef)`

```
uv run python check.py m3
uv run python m3_ppo.py                # CartPole, ~15 s
```

**You should see:** 500 within ~50k steps. PPO uses roughly 6× fewer samples than Mission 1.

**Read the other columns of the log:**

| Column | Healthy (rough) | If not |
| --- | --- | --- |
| `approx_kl` | 0.001–0.02 | Much higher: the policy is changing too fast (lr, epochs) |
| `clipfrac` | 0–0.2 | Near 0 the whole run: the clip never bites (fine on CartPole) |
| `entropy` | decreasing slowly | Collapses to ~0 early: premature determinism |
| `explained_var` | rising towards 1 | Stuck ≤ 0: the critic is useless and advantages are noise |

**Think:** in `check.py`, two of the four clip cases have zero gradient. Explain in plain words
why PPO deliberately stops learning from those samples.

---

## Mission 4: Continuous actions  ·  ~1 h  ·  `m4_gaussian.py`

**Implement:** `diag_gaussian_logp_entropy(mean, log_std, action)`, by hand, without `torch.distributions`.

```
uv run python check.py m4
uv run python m3_ppo.py --env Pendulum-v1      # ~1 min; target better than -250
```

**You should see:** the pendulum swings up and balances. Returns around -150 to -250.

**Think:** the policy's `log_std` is one learned vector, the same in every state. Plot `entropy`
over training (`plot.py runs/m3_ppo_Pendulum* --y entropy`). What is the agent doing to its own
exploration, and when?

---

## Mission 5: Hopper  ·  ~2 h + training time  ·  `m5_hopper.py`

**Implement:**
1. `RunningMeanStd.update(x)`: observation normalisation
2. `BackwardsReward.step(action)`: your first reward hack

```
uv run python check.py m5
uv run python m3_ppo.py --env Hopper-v5                  # ~5 min on an M1 for 1M steps
uv run python m3_ppo.py --env Hopper-v5 --backwards
```

**You should see:** returns past 1000 within ~100k steps, then 2000–3000 by 1M (noisy from one iteration to the next; that is normal). The backwards run will do *something*. Whether it's
hopping is for you to find out.

**Think:**
- The backwards agent maximises exactly what you asked for. Is that what you wanted?
  This is the core skill of months 2–6. Write the gap down.
- `RunningMeanStd`'s statistics get saved inside `agent.pt`. Why would deploying the network
  without them on a real robot fail silently?

Re-record any saved agent with `uv run python m3_ppo.py --watch runs/<run>/agent.pt`.

---

## Boss fight: Ablations  ·  ~1 h of compute, then the real work  ·  `boss_ablations.py`

**Read:** [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).

```
uv run python boss_ablations.py --env CartPole-v1 --seeds 3          # pipeline test, ~5 min
uv run python boss_ablations.py --env Hopper-v5 --seeds 3 --steps 300000   # ~25 min
```

Five variants × 3 seeds, each switching off exactly one trick: advantage normalisation,
clipping, GAE (λ=1), observation normalisation. You get return, KL, entropy and
explained-variance plots in `plots/`.

**The actual boss:** one paragraph per variant in `NOTEBOOK.md`: what broke, by how much,
and *why*, citing a diagnostic plot. Some tricks will matter enormously on Hopper and not
at all on CartPole. Explaining that difference is the win condition.

---

## Stretch goals (optional, all worth it)

- **Fix the truncation shortcut.** `train()` treats time-limit truncation like death, so
  the critic learns that step 1000 is a cliff. Bootstrap instead: on `trunc`, add
  `gamma * V(final_obs)` to the reward, using `info["final_obs"]`. Measure the difference on Hopper.
- **Value clipping**, from the 37-details post. Does it help? (The literature says
  "probably not".)
- **Walker2d-v5 or Ant-v5.** Same code, harder bodies. Does anything need retuning?
- **Speed.** Profile one Hopper iteration. Where does the time go: physics, the forward pass
  or Python? This intuition pays off in month 4.

## When it doesn't learn

1. `check.py` green? Unit checks catch most sign and off-by-one errors.
2. Watch the video. "Not learning" and "learning something stupid" need different fixes.
3. Check `explained_var` first: a broken critic quietly ruins everything downstream.
4. Run 3 seeds before concluding anything. One bad seed is weather, not climate.
