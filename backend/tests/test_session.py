"""Phase 4 verification: the live backend over a real WebSocket (training runs in its background thread)."""
import json
import os
import tempfile
import time

os.environ["MOREEB_CKPT_DIR"] = tempfile.mkdtemp(prefix="moreeb_test_")

import pytest
from starlette.testclient import TestClient

import server


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        yield c


def read_until(ws, pred, timeout=30.0, collect=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        raw = json.loads(ws.receive_text())
        # the server sends several frames per poll as one {type: 'frames'} message; treat each as its own message
        for m in (raw['frames'] if raw.get('type') == 'frames' else [raw]):
            if collect is not None:
                collect.append(m)
            if pred(m):
                return m
    raise AssertionError("timed out waiting for message")


def test_hello_and_rest(client):
    r = client.get("/api/terrain").json()
    assert r["nx"] * r["nz"] == len(r["heights"]) == len(r["mu"])
    with client.websocket_connect("/ws") as ws:
        h = json.loads(ws.receive_text())
        assert h["type"] == "hello" and h["status"] == "idle"
        assert h["config"]["arch"]["actor"] == [33, 64, 64, 3] and h["config"]["algorithm"] == "PPO"
        assert any(c["name"] == "untrained" for c in h["checkpoints"])


def test_live_training_pause_resume_reconnect(client):
    seen = []
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        ws.send_text(json.dumps({"cmd": "set_speed", "speed": 0}))
        ws.send_text(json.dumps({"cmd": "start"}))
        # when several frames arrive in one poll only the newest carries the network activations, so wait for one with "viz"
        f = read_until(ws, lambda m: m["type"] == "frame" and m["seq"] > 5 and "viz" in m, collect=seen)
        assert len(f["p"]) == 4 - 1 and len(f["q"]) == 4 and len(f["wa"]) == 4 and len(f["comp"]) == 4
        assert f["mode"] == "train" and "viz" in f and len(f["viz"]["a"][0]) == 64
        ep = read_until(ws, lambda m: m["type"] == "episode", timeout=60, collect=seen)
        assert ep["episode"]["id"] == 1 and "max_elev" in ep["episode"]
        st = read_until(ws, lambda m: m["type"] == "stats" and m["total_steps"] > 50, collect=seen)
        assert st["status"] == "training"
        ws.send_text(json.dumps({"cmd": "pause"}))
        read_until(ws, lambda m: m["type"] == "status" and m["status"] == "paused")
        time.sleep(0.5)
        a = server.session.total_steps
        time.sleep(0.8)
        assert server.session.total_steps == a, "training advanced while paused"
    # browser gone: training must continue independently of any client
    ws_closed_steps = server.session.total_steps
    server.session.command({"cmd": "resume"})
    time.sleep(2.0)
    assert server.session.total_steps > ws_closed_steps, "training stopped after disconnect"
    with client.websocket_connect("/ws") as ws2:
        h = json.loads(ws2.receive_text())
        assert h["type"] == "hello" and h["status"] == "training" and h["stats"]["total_steps"] > ws_closed_steps
        assert len(h["episodes"]) >= 1


def test_commands_eval_save_reward_hparams_replay(client):
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        ws.send_text(json.dumps({"cmd": "set_reward", "values": {"wheelspin": 0.2, "nonsense": 1}}))
        m = read_until(ws, lambda m: m["type"] == "config" and "reward" in m)
        assert m["applied"] == {"wheelspin": 0.2} and server.session.rw.wheelspin == 0.2
        ws.send_text(json.dumps({"cmd": "set_hparams", "values": {"lr": 1e-3, "clip": 0.15}}))
        m = read_until(ws, lambda m: m["type"] == "config" and "ppo" in m)
        assert m["ppo"]["lr"] == 1e-3 and server.session.ppo.cfg.clip == 0.15
        ws.send_text(json.dumps({"cmd": "save"}))
        m = read_until(ws, lambda m: m["type"] == "checkpoints" and m.get("saved"))
        assert any(c["name"] == m["saved"] for c in m["checkpoints"])
        ws.send_text(json.dumps({"cmd": "get_replay", "episode": 1}))
        m = read_until(ws, lambda m: m["type"] == "replay")
        assert m["frames"] and len(m["frames"][0]) == 17
        ws.send_text(json.dumps({"cmd": "get_paths", "ids": [1]}))
        m = read_until(ws, lambda m: m["type"] == "paths")
        assert "1" in m["paths"]
        ws.send_text(json.dumps({"cmd": "evaluate", "checkpoint": "untrained", "episodes": 1}))
        modes = []
        m = read_until(ws, lambda m: m["type"] == "eval_result", timeout=90, collect=modes)
        assert m["result"]["checkpoint"] == "untrained" and m["result"]["episodes"] == 1
        assert any(x["type"] == "frame" and x["mode"] == "eval" for x in modes)


def test_stop_and_reset_training(client):
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        ws.send_text(json.dumps({"cmd": "stop"}))
        read_until(ws, lambda m: m["type"] == "status" and m["status"] == "stopped")
        ws.send_text(json.dumps({"cmd": "reset_training"}))
        h = read_until(ws, lambda m: m["type"] == "hello")
        assert h["stats"]["total_steps"] == 0 and h["episodes"] == [] and h["status"] == "idle"
