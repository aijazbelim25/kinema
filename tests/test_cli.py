"""Tests for the command-line interface."""

from __future__ import annotations

import json

import pytest

from kinema.cli import main


def test_robots_lists_every_robot(capsys):
    assert main(["robots"]) == 0
    out = capsys.readouterr().out
    for name in ("ur5", "puma560", "panda_7dof", "scara", "planar_2r"):
        assert name in out


def test_fk_default_is_zero_configuration(capsys):
    assert main(["fk", "ur5"]) == 0
    out = capsys.readouterr().out
    assert "ur5 forward kinematics" in out
    assert "tool position" in out


def test_fk_with_joints(capsys):
    assert main(["fk", "ur5", "--q", "0", "-1.2", "1.4", "-0.2", "0", "0"]) == 0
    out = capsys.readouterr().out
    assert "manipulability" in out


def test_fk_json_mode(capsys):
    assert main(["fk", "ur5", "--q", "0", "0", "0", "0", "0", "0", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["q"]) == 6
    assert len(payload["T"]) == 4


def test_fk_wrong_joint_count_errors():
    with pytest.raises(SystemExit):
        main(["fk", "ur5", "--q", "1", "2"])


def test_unknown_robot_errors():
    with pytest.raises(SystemExit):
        main(["fk", "not_a_robot"])


def test_ik_converges_and_reports(capsys):
    code = main(["ik", "ur5", "--pos", "0.3", "0.1", "0.4", "--rpy", "0", "30", "0"])
    out = capsys.readouterr().out
    assert "converged" in out
    assert code in (0, 1)


def test_ik_json_schema(capsys):
    main(
        [
            "ik",
            "ur5",
            "--pos",
            "0.3",
            "0.1",
            "0.4",
            "--rpy",
            "0",
            "30",
            "0",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    for key in (
        "robot",
        "solver",
        "q",
        "success",
        "iterations",
        "pos_error_m",
        "rot_error_rad",
        "within_limits",
    ):
        assert key in payload
    assert len(payload["q"]) == 6


def test_ik_lm_solver(capsys):
    main(["ik", "ur5", "--pos", "0.3", "0.1", "0.4", "--solver", "lm"])
    assert "lm" in capsys.readouterr().out


def test_ik_multistart_solver(capsys):
    main(["ik", "planar_2r", "--pos", "1.0", "0.6", "0.0", "--solver", "multistart"])
    assert "multistart" in capsys.readouterr().out


def test_bench_small_run(capsys):
    code = main(["bench", "--robot", "planar_2r", "--trials", "15"])
    out = capsys.readouterr().out
    assert "success rate" in out
    assert "latency p50" in out
    assert code in (0, 1)


def test_bench_unknown_solver_errors():
    with pytest.raises(SystemExit):
        main(["bench", "--solver", "magic"])


def test_plot_writes_file(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    out = tmp_path / "arm.png"
    assert main(["plot", "planar_3r", "--out", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 1000


def test_plot_with_workspace(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "ws.png"
    assert main(["plot", "scara", "--workspace", "200", "--out", str(out)]) == 0
    assert out.exists()


def test_version_flag():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        main([])


def test_fk_all_robots_construct():
    """Every advertised robot must survive the CLI plumbing."""
    from kinema.cli import ROBOTS

    for name in ROBOTS:
        code = main(["fk", name])
        assert code == 0
