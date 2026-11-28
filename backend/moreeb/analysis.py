"""Educational feedback generated ONLY from measured episode statistics (no random or canned commentary).

Every sentence quotes numbers that came out of the environment for that episode; rules have cool-downs so the
feed stays readable.
"""
from __future__ import annotations


class FeedbackEngine:
    def __init__(self):
        self.reset()

    def reset(self):
        self.base_mu: list[float] = []
        self.last: dict[str, int] = {}
        self.best_elev = 0.0

    def analyze(self, ep: int, s: dict) -> list[dict]:
        msgs: list[dict] = []

        def say(kind: str, text: str, cooldown: int):
            if ep - self.last.get(kind, -10_000) >= cooldown:
                self.last[kind] = ep
                msgs.append({"episode": ep, "kind": kind, "text": f"Episode {ep}: {text}"})

        if len(self.base_mu) < 30:
            self.base_mu.append(s["mean_mu"])
        base = sum(self.base_mu) / len(self.base_mu)

        if s["success"]:
            say("success", f"The agent has reached the summit in {s['time']:.1f} s "
                f"(mean wheel slip {s['mean_slip']:.2f}). A successful climb!", 0)
        elif s["reason"] == "flipped":
            say("flip", f"The truck rolled over at {s['max_elev']:.0f} m elevation (tilt reached "
                f"{_tilt(s['min_up']):.0f}° from upright).", 3)
        elif s["reason"] == "out_of_bounds":
            say("oob", f"The truck left the climbing area at x = {s['final_x']:.0f} m after reaching {s['max_elev']:.0f} m.", 5)
        elif s["reason"] == "stuck":
            say("stuck", f"No progress for the stuck-timeout; the climb ended at {s['max_elev']:.0f} m "
                f"({s['final_dist']:.0f} m from the summit).", 10)

        if s["spin_frac"] > 0.30 and s["mean_thr"] > 0.65:
            say("spin", f"Excessive throttle (mean {s['mean_thr']:.2f}) is causing significant wheelspin: slip was above "
                f"0.5 on {s['spin_frac']:.0%} of the steps, so the tyres dig in and lose traction.", 15)
        hi, lo = s.get("thr_hi_slip"), s.get("thr_lo_slip")
        if hi is not None and lo is not None and s["n_hi_slip"] >= 15 and lo - hi >= 0.15:
            say("adapt", f"The agent is reducing throttle when wheel slip increases (throttle {hi:.2f} while slipping "
                f"vs {lo:.2f} when gripping).", 15)
        if ep > 30 and s["mean_mu"] - base >= 0.06 and s["max_elev"] > 5:
            say("route", f"The agent is following a higher-traction route (mean ground friction {s['mean_mu']:.2f} "
                f"vs {base:.2f} in its first 30 attempts).", 25)
        if ep > 30 and s["mean_speed"] >= 6.0 and s["spin_frac"] < 0.15 and s["max_elev"] > 10:
            say("momentum", f"The agent is maintaining momentum (mean speed {s['mean_speed']:.1f} m/s) with little "
                f"wheelspin ({s['spin_frac']:.0%} of steps).", 25)
        if s["back_slide"] > 8:
            say("slide", f"The truck slid backward {s['back_slide']:.0f} m after its best point.", 10)
        if s["max_elev"] > self.best_elev + 1.0:
            say("best", f"New best elevation: {s['max_elev']:.1f} m (previous {self.best_elev:.1f} m).", 5)
        self.best_elev = max(self.best_elev, s["max_elev"])
        return msgs


def _tilt(min_up: float) -> float:
    import math
    return math.degrees(math.acos(max(-1.0, min(1.0, min_up))))
