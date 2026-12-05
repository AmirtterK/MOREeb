"""Policy-collapse guard: restore best.pt and lower the learning rate when recent reward falls far below the best."""
import numpy as np
import torch

from moreeb.session import TrainingSession


def _episodes(n, reward):
    return [{"id": i, "reward": reward, "max_elev": 30.0, "success": False} for i in range(n)]


def test_rollback_restores_best_checkpoint_and_lowers_lr(tmp_path):
    notes = []
    s = TrainingSession(tmp_path, notes.append)
    try:
        s._save_ckpt("best", "best")
        good = [p.detach().clone() for p in s.ppo.policy.parameters()]
        s.best_recent, s.best_recent_ep = 200.0, 0
        with torch.no_grad():
            for p in s.ppo.policy.parameters():
                p.add_(1.0)  # the policy "collapses"
        s.episodes = 100
        s.recent.extend(_episodes(30, 50.0))
        s.updates = 42
        s._maybe_rollback(50.0)
        assert all(torch.equal(a, b) for a, b in zip(good, s.ppo.policy.parameters()))
        assert s.rollbacks == 1 and s.ppo.lr_scale == 0.5 and s.ppo.updates == 42 and len(s.recent) == 0
        assert any(m.get("type") == "notice" and "collapsed" in m["message"] for m in notes)
    finally:
        s.shutdown()


def test_no_rollback_when_recent_is_close_to_best_or_too_soon(tmp_path):
    s = TrainingSession(tmp_path, lambda m: None)
    try:
        s._save_ckpt("best", "best")
        s.best_recent, s.best_recent_ep = 200.0, 0
        s.recent.extend(_episodes(30, 150.0))
        s.episodes = 100
        s._maybe_rollback(150.0)          # only 25% below the best: normal noise
        assert s.rollbacks == 0
        s.recent.extend(_episodes(30, 50.0))
        s.episodes = 40                   # collapse, but fewer than `rollback_patience` episodes since the best
        s._maybe_rollback(50.0)
        assert s.rollbacks == 0
        s.ppo_cfg.rollback = False
        s.episodes = 100
        s._maybe_rollback(50.0)           # switched off
        assert s.rollbacks == 0
    finally:
        s.shutdown()