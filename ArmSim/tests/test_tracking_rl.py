"""Tests for the hardware link, tracking analysis and RL pieces.  python tests/test_tracking_rl.py"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from armsim import presets  # noqa: E402
from armsim.hardware import VirtualArmLink  # noqa: E402
from armsim.tracking import TrackingLog, analyse, estimate_lag  # noqa: E402

DEG = np.pi / 180


def test_feedback_parsing_with_and_without_timestamp():
    r = presets.industrial_parts()
    link = VirtualArmLink(r, perfect=True)
    link.connect()
    link.parse("P 1 2 3 4 5 6")
    assert np.allclose(link.feedback_q / DEG, [1, 2, 3, 4, 5, 6]) and link.feedback_robot_ms is None
    link.parse("P 1234 6 5 4 3 2 1")
    assert np.allclose(link.feedback_q / DEG, [6, 5, 4, 3, 2, 1]) and link.feedback_robot_ms == 1234
    link.parse("L 0.1 0.2 0.3 0.4 0.5 0.6")
    assert np.allclose(link.feedback_load, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    link.parse("P bad line")          # ignored, no crash


def test_virtual_arm_follows_with_lag():
    r = presets.industrial_parts()
    link = VirtualArmLink(r, perfect=False, noise_deg=0.0)
    link.connect()
    target = np.radians([20, 10, -10, 0, 15, 0])
    link.send_joints(target, 0.3)
    link.stream(100)
    t0 = time.time()
    while time.time() - t0 < 1.5:
        link.poll()
        time.sleep(0.01)
    err = np.abs(link.feedback_q - target) / DEG
    assert len(link.samples) > 50
    assert err.max() < 5.0              # it got there (within sag/backlash)
    assert err.max() > 0.01             # but not perfectly - it is the realistic one


def test_lag_estimate_and_analysis():
    t = np.arange(0, 6, 0.02)
    ref = np.radians(20) * np.sin(2 * np.pi * t / 2)
    meas = np.radians(20) * np.sin(2 * np.pi * (t - 0.12) / 2)
    lag = estimate_lag(t, ref, meas)
    assert abs(lag - 0.12) < 0.03
    r = presets.simple_3()
    R = np.zeros((len(t), 3))
    M = np.zeros((len(t), 3))
    R[:, 1], M[:, 1] = ref, meas
    a = analyse(r, t, R, M)
    assert a["joints"][1]["max"] > 1 and a["tcp"]["max"] > 1


def test_tracking_csv_roundtrip():
    log = TrackingLog(3, maxlen=None)
    for k in range(20):
        log.add(k * 0.05, np.ones(3) * k * DEG, None, np.ones(3) * (k + 0.5) * DEG)
    p = Path(tempfile.mkdtemp()) / "t.csv"
    log.save_csv(p)
    log2 = TrackingLog.load_csv(p)
    assert log2.n == 3 and len(log2) == 20
    assert np.allclose(np.array(log2.meas)[-1] / DEG, 19.5, atol=1e-3)


def test_env_and_policy_save_load():
    from gymnasium.utils.env_checker import check_env
    from armsim.env import ArmReachEnv
    from armsim.rl import Policy, PPOTrainer, TrainConfig
    r = presets.simple_3()
    check_env(ArmReachEnv(r), skip_render_check=True)
    check_env(ArmReachEnv(r, with_orientation=True, q_noise_deg=0.3, action_noise=0.05, length_sigma=0.01),
              skip_render_check=True)
    tr = PPOTrainer(r, TrainConfig(total_steps=4096))
    stats = list(tr.run())
    assert stats and "preview" in stats[-1]
    p = Path(tempfile.mkdtemp()) / "p.npz"
    tr.policy.save(p, tr.cfg, r.name)
    pol = Policy.load(p)
    obs, _ = ArmReachEnv(r, **tr.cfg.env_kwargs()).reset(seed=0)
    assert np.allclose(pol.act(obs), tr.policy.act(obs))
    assert pol.config().tol_mm == tr.cfg.tol_mm


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
