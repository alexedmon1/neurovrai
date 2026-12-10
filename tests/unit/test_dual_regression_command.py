"""func.dual_regression: the command is built in FSL's argument order (dual_regression v0.6).

FSL is not needed: subprocess.run is replaced by a recorder.
"""
import subprocess
from pathlib import Path

import pytest

from neurovrai.analysis.func import dual_regression as dr


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dr.subprocess, "run", fake_run)
    return calls


def _run(tmp_path, **kw):
    return dr.run_dual_regression(group_ic_maps=tmp_path / "melodic_IC.nii.gz",
                                  subject_files=[tmp_path / "s1.nii.gz", tmp_path / "s2.nii.gz"],
                                  output_dir=tmp_path / "dr", validate_inputs=False, **kw)


@pytest.fixture
def ic(tmp_path, monkeypatch):
    class Img:
        shape = (4, 4, 4, 3)
    monkeypatch.setattr(dr.nib, "load", lambda p: Img())


def test_with_a_design(tmp_path, recorded, ic):
    _run(tmp_path, design_mat=tmp_path / "design.mat", contrast_con=tmp_path / "design.con",
         n_permutations=500, des_norm=True)
    cmd = recorded[0]
    assert cmd[0] == "dual_regression"
    assert cmd[2:6] == ["1", str((tmp_path / "design.mat").resolve()),
                        str((tmp_path / "design.con").resolve()), "500"]
    assert cmd[6] == str((tmp_path / "dr").resolve()) and len(cmd) == 9


def test_group_mean_without_a_design(tmp_path, recorded, ic):
    _run(tmp_path)
    assert recorded[0][2:6] == ["0", "-1", "1", str((tmp_path / "dr").resolve())]


def test_refuses_what_fsl_cannot_do(tmp_path, recorded, ic):
    with pytest.raises(ValueError, match="always demeans"):
        _run(tmp_path, demean=False)
    with pytest.raises(ValueError, match="together"):
        _run(tmp_path, design_mat=tmp_path / "design.mat")
    assert not recorded
