"""Phase 3 verification: PPO mechanics (not 'does it solve the hill' - that is shown by actual training runs)."""
import numpy as np
import pytest
import torch

from moreeb.config import PPOConfig
from moreeb.env import MoreebEnv, OBS_DIM
from moreeb.evaluation import load_checkpoint, run_eval, save_checkpoint
from moreeb.ppo import PPO


def collect(ppo, env, n):
    obs, _ = env.reset(seed=0)
    for _ in range(n):
        o = ppo.act(obs, with_acts=False)
        nobs, r, te, tr, _ = env.step(o["action"])
        ppo.store(obs, o["raw"], o["logp"], o["value"], r, te or tr, ppo.value(nobs) if tr and not te else 0.0)
        obs = env.reset()[0] if (te or tr) else nobs
    return obs


def test_update_changes_weights_and_reports_real_losses():
    ppo = PPO(OBS_DIM, PPOConfig(n_steps=256, batch_size=64, n_epochs=3))
    env = MoreebEnv()
    before = [p.detach().clone() for p in ppo.policy.parameters()]
    obs = collect(ppo, env, 256)
    assert ppo.ready()
    m = ppo.update(obs, False)
    after = list(ppo.policy.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    for k in ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction"):
        assert np.isfinite(m[k]), k
    assert not ppo.ready()  # buffer cleared


def test_actions_within_bounds_and_deterministic_mode():
    ppo = PPO(OBS_DIM, PPOConfig())
    o = np.zeros(OBS_DIM, np.float32)
    for _ in range(50):
        a = ppo.act(o)["action"]
        assert 0 <= a[0] <= 1 and -1 <= a[1] <= 1 and 0 <= a[2] <= 1
    d1, d2 = ppo.act(o, True), ppo.act(o, True)
    assert np.allclose(d1["action"], d2["action"])
    assert len(d1["acts"]["actor"]) == 2 and d1["acts"]["actor"][0].shape == (64,)


def test_checkpoint_roundtrip(tmp_path):
    ppo = PPO(OBS_DIM, PPOConfig(n_steps=128, batch_size=64))
    obs = collect(ppo, MoreebEnv(), 128)
    ppo.update(obs, False)
    save_checkpoint(tmp_path / "c.pt", ppo, {"steps": 128})
    ppo2 = PPO(OBS_DIM, PPOConfig(seed=99))
    ppo2.load_state_dict(load_checkpoint(tmp_path / "c.pt")["state"])
    o = np.random.default_rng(0).normal(size=OBS_DIM).astype(np.float32)
    assert np.allclose(ppo.act(o, True)["action"], ppo2.act(o, True)["action"])


def test_eval_does_not_touch_policy():
    ppo = PPO(OBS_DIM, PPOConfig())
    w = [p.detach().clone() for p in ppo.policy.parameters()]
    res = run_eval(ppo.policy, MoreebEnv(), 1)
    assert len(res) == 1 and all(torch.equal(a, b) for a, b in zip(w, ppo.policy.parameters()))


def test_hparams_hot_swap():
    ppo = PPO(OBS_DIM, PPOConfig())
    applied = ppo.set_hparams({"lr": 1e-3, "clip": 0.1, "bogus": 5})
    assert applied == {"lr": 1e-3, "clip": 0.1} and ppo.cfg.clip == 0.1


def test_learning_rate_schedule_and_rollback_scale():
    ppo = PPO(OBS_DIM, PPOConfig(lr=1e-3, lr_min_frac=0.1))
    assert ppo.current_lr() == pytest.approx(1e-3)
    ppo.progress = 0.5
    assert ppo.current_lr() == pytest.approx(5e-4)
    ppo.progress = 1.0
    assert ppo.current_lr() == pytest.approx(1e-4)  # floored at lr_min_frac
    ppo.lr_scale = 0.5
    assert ppo.current_lr() == pytest.approx(5e-5)
    ppo.cfg.anneal_lr = False
    assert ppo.current_lr() == pytest.approx(5e-4)


def test_update_reports_the_scheduled_learning_rate():
    ppo = PPO(OBS_DIM, PPOConfig(n_steps=128, batch_size=64, n_epochs=2, lr=1e-3))
    obs = collect(ppo, MoreebEnv(), 128)
    ppo.progress = 0.5
    m = ppo.update(obs, False)
    assert m["lr"] == pytest.approx(5e-4) and all(g["lr"] == pytest.approx(5e-4) for g in ppo.opt.param_groups)


def test_new_hparams_hot_swap_including_bool():
    ppo = PPO(OBS_DIM, PPOConfig())
    applied = ppo.set_hparams({"anneal_lr": False, "rollback_drop": 0.5, "rollback_patience": 10})
    assert applied == {"anneal_lr": False, "rollback_drop": 0.5, "rollback_patience": 10}