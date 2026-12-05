"""Run with:  python -m pytest tests   (or just: python tests/test_kinematics.py)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from armsim import Robot, all_solvers, run_solver, analytic_solutions, DEG  # noqa: E402
from armsim.transforms import pose_error, rpy_to_R, R_to_rpy, rotvec_from_R, R_from_rotvec  # noqa: E402
from armsim.benchmark import make_targets  # noqa: E402


def test_rpy_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        rpy = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
        assert np.allclose(rpy_to_R(*R_to_rpy(rpy_to_R(*rpy))), rpy_to_R(*rpy), atol=1e-9)


def test_rotvec_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(200):
        w = rng.normal(size=3)
        w *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(w)
        assert np.allclose(rotvec_from_R(R_from_rotvec(w)), w, atol=1e-7)


def test_home_pose_shape():
    r = Robot.default()
    T = r.fk(np.zeros(6), tcp=False)
    # upper arm vertical, forearm horizontal: flange at x = 64 + 222 + 36, z = 169 + 305
    assert np.allclose(T[:3, 3], [0.322, 0, 0.474], atol=1e-9)
    assert np.allclose(T[:3, 2], [1, 0, 0], atol=1e-9)   # flange points +X


def test_jacobian_matches_finite_difference():
    r = Robot.default()
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = r.random_q(rng)
        J = r.jacobian(q)
        h = 1e-6
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            e = pose_error(r.fk(q), r.fk(q + dq)) / h
            assert np.allclose(J[:, i], e, atol=1e-4)


def test_analytic_ik_exact():
    r = Robot.default()
    q_true, targets = make_targets(r, 200, seed=4)
    for q, T in zip(q_true, targets):
        sols = analytic_solutions(r, T)
        assert sols, "no solution for a reachable target"
        for s in sols:
            e = pose_error(r.fk(s), T)
            assert np.linalg.norm(e) < 1e-8
        assert any(np.allclose(np.cos(s - q), 1, atol=1e-6) for s in sols)


def test_analytic_ik_with_changed_lengths():
    r = Robot.default()
    r.set_segment_lengths({"base_height": 120, "shoulder_offset": 0, "upper_arm": 250,
                           "elbow_offset": 40, "forearm": 300, "wrist_to_flange": 60})
    q_true, targets = make_targets(r, 100, seed=5)
    for T in targets:
        for s in analytic_solutions(r, T):
            assert np.linalg.norm(pose_error(r.fk(s), T)) < 1e-8


def test_numeric_solvers_converge_near_seed():
    r = Robot.default()
    solvers, _ = all_solvers(ROOT / "algorithms")
    q_true, targets = make_targets(r, 30, seed=6)
    rng = np.random.default_rng(7)
    for name in ["Damped least squares", "Jacobian pseudo-inverse", "Analytic (spherical wrist)"]:
        ok = 0
        for q, T in zip(q_true, targets):
            q0 = r.clamp(q + rng.uniform(-15, 15, 6) * DEG)
            ok += run_solver(solvers[name], r, T, q0).success
        assert ok >= 27, f"{name}: only {ok}/30"


def test_plugins_load():
    solvers, errors = all_solvers(ROOT / "algorithms")
    assert not errors, errors
    assert any("template" in n for n in solvers)


def test_config_roundtrip(tmp_path=None):
    import tempfile
    r = Robot.default()
    p = Path(tempfile.mkdtemp()) / "r.json"
    r.save(p)
    r2 = Robot.load(p)
    q = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    assert np.allclose(r.fk(q), r2.fk(q))


def test_gravity_torque_sign_and_size():
    r = Robot.default()
    tau = r.gravity_torques(np.array([0, 90, -90, 0, 0, 0]) * DEG)  # arm stretched horizontally
    assert abs(tau[1]) > abs(tau[2]) > 0.1    # shoulder works hardest
    assert abs(tau[0]) < 1e-9                 # base yaw carries no gravity torque




def test_presets_jacobian_and_ik():
    from armsim import presets
    solvers, _ = all_solvers(ROOT / "algorithms")
    for name in presets.PRESETS:
        r = presets.make(name)
        rng = np.random.default_rng(8)
        q = r.random_q(rng)
        J = r.jacobian(q)
        for i in range(r.n):
            dq = np.zeros(r.n)
            dq[i] = 1e-6
            assert np.allclose(J[:, i], pose_error(r.fk(q), r.fk(q + dq)) / 1e-6, atol=1e-4), name
        q_true, targets = make_targets(r, 15, seed=9)
        po = r.n < 6
        ok = sum(run_solver(solvers["Damped least squares"], r, T,
                            r.clamp(qt + rng.uniform(-10, 10, r.n) * DEG), position_only=po).success
                 for qt, T in zip(q_true, targets))
        assert ok >= 14, f"{name}: {ok}/15"


def test_builder_matches_classic_industrial():
    from armsim import presets
    a, b = presets.industrial_classic(), presets.industrial_parts()
    # same home pose (joint directions may differ between the two descriptions)
    Ta, Tb = a.fk(a.home), b.fk(b.home)
    assert np.allclose(Ta[:3, 3], Tb[:3, 3], atol=1e-9) and np.allclose(Ta[:3, 2], Tb[:3, 2], atol=1e-9)


def test_mount_and_chain_roundtrip():
    import tempfile
    from armsim import presets
    r = presets.humanoid_7()
    p = Path(tempfile.mkdtemp()) / "h.json"
    r.save(p)
    r2 = Robot.load(p)
    assert r2.model == "parts" and r2.n == 7 and r2.appearance["shape"] == "tapered"
    q = r.random_q(np.random.default_rng(11))
    assert np.allclose(r.fk(q), r2.fk(q))
    assert r.fk(np.zeros(7))[2, 3] < 0.72      # hangs down from the shoulder


def test_analytic_with_moved_mount():
    r = Robot.default()
    r.mount_xyz = np.array([0.2, -0.1, 0.3])
    r.mount_rpy = np.array([0.1, 0.0, 0.5])
    _, targets = make_targets(r, 50, seed=12)
    for T in targets:
        sols = analytic_solutions(r, T)
        assert sols and all(np.linalg.norm(pose_error(r.fk(s), T)) < 1e-8 for s in sols)


def test_dh_to_parts_exact():
    a = Robot.default()
    b = a.copy()
    b.convert_to_parts()
    rng = np.random.default_rng(13)
    for _ in range(50):
        q = a.random_q(rng)
        assert np.allclose(a.fk(q), b.fk(q), atol=1e-12)


def test_old_chain_file_loads_as_parts():
    import json, tempfile
    from armsim.robot import Joint
    joints = [Joint("A", motion="twist", length=0.1, side_x=0.02, qmin=-3, qmax=3),
              Joint("B", motion="bend", length=0.2, offset=0.3, qmin=-3, qmax=3)]
    old = Robot(joints, model="chain", structure="custom")
    p = Path(tempfile.mkdtemp()) / "old.json"
    old.save(p)
    new = Robot.load(p)
    assert new.model == "parts"
    q = np.array([0.4, -0.7])
    assert np.allclose(old.fk(q), new.fk(q), atol=1e-12)


def test_parts_segment_types_and_motor_maths():
    from armsim.parts import new_joint, new_segment
    parts = [new_joint("rotate", "A", motor="NEMA 17 stepper (42×48 mm)", gear="Cycloidal 19:1 (printed)"),
             new_segment("bend", "L", 50, length2_mm=30),
             new_joint("side", "B"), new_segment("offset", "O", 20, dx_mm=10, dy_mm=5)]
    r = Robot([], model="parts", parts=parts, structure="custom")
    r.tools[r.active_tool].xyz[:] = 0
    T = r.fk(np.zeros(2))
    # up 50, bend 90 deg about y (z -> +x), 30 along +x, then (10, 5, 20) in the bent frame
    assert np.allclose(T[:3, 3], [0.03 + 0.02, 0.005, 0.05 - 0.01], atol=1e-12)
    j = r.joints[0]
    assert abs(j.available_torque() - 0.5 * 19 * 0.8) < 1e-9
    assert abs(np.degrees(j.motor_joint_speed()) - 600 * 6 / 19) < 1e-6
    # motor mass of joint B loads joint A only when the arm is not vertical
    assert r.gravity_torques(np.zeros(2)).shape == (2,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
