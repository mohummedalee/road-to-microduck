"""
Mission checks.   uv run python check.py m1   (or m2 ... m5, or "all")

Each check pins down one function you wrote against hand-computed numbers or
known properties. Passing means "correct", not "tuned". Training is still the real test.
"""
import math
import sys
import traceback

import numpy as np
import torch

PASS, FAIL, TODO = "\033[32m✓\033[0m", "\033[31m✗\033[0m", "\033[33m·\033[0m"
results = []


def check(name, hint=""):
    def deco(fn):
        def run():
            try:
                fn()
                print(f"  {PASS} {name}")
                results.append(True)
            except NotImplementedError:
                print(f"  {TODO} {name}: not implemented yet")
                results.append(False)
            except AssertionError as e:
                print(f"  {FAIL} {name}: {e}")
                if hint:
                    print(f"      hint: {hint}")
                results.append(False)
            except Exception:
                print(f"  {FAIL} {name}: crashed")
                traceback.print_exc(limit=3)
                results.append(False)
        run()          # checks run as soon as they're defined, in order
        return fn
    return deco


def close(a, b, tol=1e-4):
    return np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=tol)


# ============================================================================ m1
def m1():
    from m1_reinforce import policy_gradient_loss, reward_to_go

    @check("reward_to_go: simple discounting", "G_t = r_t + gamma * G_{t+1}, walking backwards")
    def _():
        g = reward_to_go(np.array([1.0, 1.0, 1.0]), 0.5)
        assert close(g, [1.75, 1.5, 1.0]), f"got {g}, want [1.75, 1.5, 1.0]"

    @check("reward_to_go: sparse reward at the end")
    def _():
        g = reward_to_go(np.array([0.0, 0.0, 10.0]), 0.9)
        assert close(g, [8.1, 9.0, 10.0]), f"got {g}, want [8.1, 9.0, 10.0]"

    @check("reward_to_go: float32, same length")
    def _():
        g = reward_to_go(np.ones(7, dtype=np.float32), 0.99)
        assert len(g) == 7 and g.dtype == np.float32, f"len {len(g)}, dtype {g.dtype}"

    @check("policy_gradient_loss: value", "negative mean of logp * weights")
    def _():
        logp = torch.tensor([-0.5, -1.0, -2.0], requires_grad=True)
        loss = policy_gradient_loss(logp, torch.tensor([1.0, 2.0, 3.0]))
        assert loss.dim() == 0, "loss must be a scalar"
        assert close(loss.item(), 8.5 / 3), f"got {loss.item():.4f}, want {8.5 / 3:.4f}"

    @check("policy_gradient_loss: gradient points uphill", "gradient wrt logp should be -w / B")
    def _():
        logp = torch.tensor([-0.5, -1.0], requires_grad=True)
        policy_gradient_loss(logp, torch.tensor([2.0, -4.0])).backward()
        assert close(logp.grad, [-1.0, 2.0]), f"grad {logp.grad.tolist()}, want [-1.0, 2.0]"



# ============================================================================ m2
def m2():
    from m2_critic import compute_advantages, value_loss

    @check("value_loss: MSE")
    def _():
        out = value_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 4.0]))
        assert close(out.item(), 2.5), f"got {out.item()}, want 2.5"

    @check("compute_advantages: G - V")
    def _():
        a = compute_advantages(torch.tensor([3.0, 5.0]), torch.tensor([1.0, 1.0]), normalize=False)
        assert close(a, [2.0, 4.0]), f"got {a.tolist()}"

    @check("compute_advantages: no gradient into the critic", "detach() the values")
    def _():
        v = torch.tensor([1.0, 1.0], requires_grad=True)
        a = compute_advantages(torch.tensor([3.0, 5.0]), v, normalize=True)
        assert not a.requires_grad, "advantages still require grad"

    @check("compute_advantages: normalisation")
    def _():
        a = compute_advantages(torch.tensor([1.0, 2.0, 3.0, 10.0]), torch.zeros(4), normalize=True)
        assert abs(a.mean().item()) < 1e-5 and abs(a.std().item() - 1) < 1e-3, \
            f"mean {a.mean().item():.3g}, std {a.std().item():.3g}"



# ============================================================================ m3
def m3():
    from m3_ppo import compute_gae, ppo_policy_loss

    R = torch.tensor([[1., 0.], [0., 1.], [2., 1.], [1., 0.]])
    V = torch.tensor([[.5, .2], [.3, .4], [1., .1], [.2, .6]])
    D = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [0., 0.]])
    LV = torch.tensor([.7, .3])

    @check("compute_gae: matches hand-computed values (2 envs, episode ends mid-rollout)",
           "loop t backwards; carry A_{t+1} and V(s_{t+1}); mask both with (1 - done_t)")
    def _():
        adv, ret = compute_gae(R, V, D, LV, 0.9, 0.8)
        want = [[1.7204, 0.592], [1.32, 0.6], [1.0, 1.2024], [1.43, -0.33]]
        assert close(adv, want), f"advantages\n{adv}\nwant\n{torch.tensor(want)}"
        assert close(ret, adv + V), "returns should be advantages + values"

    @check("compute_gae: lambda=0 is one-step TD error")
    def _():
        adv, _ = compute_gae(R, V, D, LV, 0.9, 0.0)
        nxt = torch.cat([V[1:], LV[None]])
        td = R + 0.9 * nxt * (1 - D) - V
        assert close(adv, td), "with lam=0, A_t should equal delta_t"

    @check("compute_gae: lambda=1 is Monte-Carlo return minus V (no episode ends)")
    def _():
        r, v, d, lv = torch.ones(3, 1), torch.zeros(3, 1), torch.zeros(3, 1), torch.tensor([10.0])
        adv, _ = compute_gae(r, v, d, lv, 0.5, 1.0)
        assert close(adv[:, 0], [1.75 + 1.25, 1.5 + 2.5, 1.0 + 5.0]), f"got {adv[:, 0].tolist()}"

    def case(adv, ratio):
        new = torch.tensor([math.log(ratio)], requires_grad=True)
        loss = ppo_policy_loss(new, torch.tensor([0.0]), torch.tensor([adv]), 0.2)
        loss.backward()
        return loss.item(), new.grad.abs().item()

    @check("ppo_policy_loss: A>0, ratio above band -> clipped, zero gradient",
           "min(ratio*A, clip(ratio)*A), then negate")
    def _():
        loss, g = case(1.0, 1.5)
        assert close(loss, -1.2) and g < 1e-8, f"loss {loss:.3f} (want -1.2), |grad| {g:.3g} (want 0)"

    @check("ppo_policy_loss: A<0, ratio above band -> NOT clipped (the pessimistic side)")
    def _():
        loss, g = case(-1.0, 1.5)
        assert close(loss, 1.5) and g > 0, f"loss {loss:.3f} (want 1.5), |grad| {g:.3g} (want > 0)"

    @check("ppo_policy_loss: A>0, ratio below band -> NOT clipped")
    def _():
        loss, g = case(1.0, 0.5)
        assert close(loss, -0.5) and g > 0, f"loss {loss:.3f} (want -0.5), |grad| {g:.3g}"

    @check("ppo_policy_loss: A<0, ratio below band -> clipped, zero gradient")
    def _():
        loss, g = case(-1.0, 0.5)
        assert close(loss, 0.8) and g < 1e-8, f"loss {loss:.3f} (want 0.8), |grad| {g:.3g} (want 0)"



# ============================================================================ m4
def m4():
    from torch.distributions import Normal
    from m4_gaussian import diag_gaussian_logp_entropy

    torch.manual_seed(0)
    mean, log_std, act = torch.randn(5, 3), torch.randn(5, 3) * 0.5, torch.randn(5, 3)
    ref = Normal(mean, log_std.exp())

    @check("diag_gaussian: log-prob, summed over action dims", "shape should be [B], not [B, act_dim]")
    def _():
        logp, _ = diag_gaussian_logp_entropy(mean, log_std, act)
        assert logp.shape == (5,), f"shape {tuple(logp.shape)}"
        assert close(logp, ref.log_prob(act).sum(-1)), "values differ from torch.distributions.Normal"

    @check("diag_gaussian: entropy, summed over action dims")
    def _():
        _, ent = diag_gaussian_logp_entropy(mean, log_std, act)
        assert ent.shape == (5,), f"shape {tuple(ent.shape)}"
        assert close(ent, ref.entropy().sum(-1)), "values differ from torch.distributions.Normal"

    @check("diag_gaussian: gradients reach mean and log_std")
    def _():
        m, s = mean.clone().requires_grad_(), log_std.clone().requires_grad_()
        logp, ent = diag_gaussian_logp_entropy(m, s, act)
        (logp.sum() + ent.sum()).backward()
        assert m.grad is not None and s.grad is not None, "no gradient"



# ============================================================================ m5
def m5():
    import gymnasium as gym
    from m5_hopper import BackwardsReward, RunningMeanStd

    @check("RunningMeanStd: matches mean/var of all data seen", "see the merge formulas in the docstring")
    def _():
        torch.manual_seed(0)
        rms = RunningMeanStd(4)
        ptr = rms.mean.data_ptr()
        batches = [torch.randn(n, 4) * torch.tensor([0.1, 1, 10, 100]) + 3 for n in (7, 64, 300)]
        for b in batches:
            rms.update(b)
        allx = torch.cat(batches)
        assert close(rms.mean, allx.mean(0), 1e-2), f"mean {rms.mean.tolist()}"
        assert np.allclose(rms.var, allx.var(0, unbiased=False), rtol=1e-3), f"var {rms.var.tolist()}"
        assert rms.mean.data_ptr() == ptr, "replace buffers in place with .copy_()"

    @check("BackwardsReward: forward term flipped, rest unchanged")
    def _():
        base, back = gym.make("Hopper-v5"), BackwardsReward(gym.make("Hopper-v5"))
        base.reset(seed=1)
        back.reset(seed=1)
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.uniform(-1, 1, 3).astype(np.float32)
            _, r0, *_, info = base.step(a)
            _, r1, *_ = back.step(a)
            want = r0 - 2 * info["reward_forward"]
            assert close(r1, want), f"got {r1:.4f}, want {want:.4f}"



MISSIONS = {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = list(MISSIONS)
    for m in which:
        print(f"\n{m}")
        MISSIONS[m]()
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} passed" + ("  ...ship it." if n_ok == len(results) else ""))
    sys.exit(0 if n_ok == len(results) else 1)
