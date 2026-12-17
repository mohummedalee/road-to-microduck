"""
Overlay learning curves.

    uv run python plot.py runs/m1_* runs/m2_*              # -> plots/latest.png
    uv run python plot.py runs/m3_* --y approx_kl --out plots/kl.png

Runs with the same name apart from the seed/timestamp are grouped and drawn as
mean with a min-max band. Pass --label-by-seed to see every seed separately.
"""
import argparse
import re

from common import HERE, plot_runs

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--y", default="episode_return")
p.add_argument("--out", default=str(HERE / "plots" / "latest.png"))
p.add_argument("--smooth", type=int, default=5)
p.add_argument("--label-by-seed", action="store_true")
a = p.parse_args()

labels = None
if not a.label_by_seed:
    # m3_ppo_Hopper-v5_s2-20261216-101500  ->  m3_ppo_Hopper-v5
    labels = [re.sub(r"_s\d+-\d{8}-\d{6}$", "", r.rstrip("/").split("/")[-1]) for r in a.runs]
plot_runs(a.runs, a.out, y=a.y, smooth=a.smooth, labels=labels)
