"""
Boss fight: Ablations. Which PPO tricks actually matter?

    uv run python boss_ablations.py --env Hopper-v5 --seeds 3 --steps 300000
    uv run python boss_ablations.py --env Hopper-v5 --only baseline,no_adv_norm   # a subset

Runs the baseline config and one-trick-removed variants, N seeds each, then plots
them together in plots/ablations_<env>.png. Each variant switches off exactly one
thing. Add your own to VARIANTS (any m3_ppo.py flag works).

Budget: Hopper at 300k steps is ~1.5 min per run on an M1, so 5 variants x 3
seeds is ~25 min. Start with CartPole (seconds per run) to test the
pipeline.

Then the actual boss: one paragraph per variant in NOTEBOOK.md. What happened,
and *why*. Back it with a second plot (approx_kl, entropy, explained_var) where you can.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from common import HERE, RUNS, plot_runs

VARIANTS = {
    "baseline":      [],
    "no_adv_norm":   ["--adv-norm", "false"],
    "no_clip":       ["--clip-coef", "1000"],         # effectively unclipped
    "gae_lambda_1":  ["--gae-lambda", "1.0"],         # Monte-Carlo advantages
    "no_norm_obs":   ["--norm-obs", "false"],
    # ideas: "epochs_30": ["--epochs", "30"], "no_anneal": ["--anneal-lr", "false"],
}

p = argparse.ArgumentParser()
p.add_argument("--env", default="CartPole-v1")
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--steps", type=int, default=None, help="override total_steps")
p.add_argument("--only", default=None, help="comma-separated variant names")
a = p.parse_args()

names = a.only.split(",") if a.only else list(VARIANTS)
run_dirs, labels = [], []
for name in names:
    for seed in range(a.seeds):
        cmd = [sys.executable, str(HERE / "m3_ppo.py"), "--env", a.env, "--seed", str(seed),
               "--tag", f"abl-{name}", *VARIANTS[name]]
        if a.steps:
            cmd += ["--total-steps", str(a.steps)]
        print(f"\n>>> {name}  seed {seed}\n    {' '.join(cmd[1:])}", flush=True)
        before = set(RUNS.glob("*")) if RUNS.exists() else set()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        new = sorted(set(RUNS.glob("*")) - before)
        run_dirs += new
        labels += [name] * len(new)

out = HERE / "plots" / f"ablations_{a.env}.png"
plot_runs(run_dirs, out, labels=labels)
for y in ("approx_kl", "entropy", "explained_var"):
    plot_runs(run_dirs, out.with_name(f"ablations_{a.env}_{y}.png"), y=y, labels=labels)
