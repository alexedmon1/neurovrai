"""eddy's --data_is_shelled: decided from the b-values (diffusion.eddy.data_is_shelled: auto)."""

import numpy as np
import pytest

from neurovrai.preprocess.workflows.dwi_preprocess import bvals_are_shelled, create_eddy_node

GE_NODDI = [0] * 23 + [300] * 8 + [700] * 32 + [2000] * 64          # eddy's own check rejects this
PHILIPS = [0] * 7 + [995, 1000, 1005] * 10 + [2000] * 30 + [3000] * 30


@pytest.mark.parametrize("bvals, expected", [
    (GE_NODDI, True),
    (PHILIPS, True),                                   # nominal shells written as 995/1005
    ([0, 5, 1000, 1000, 1000], True),                  # b=5 counts as b=0
    ([0] * 3, False),                                  # no diffusion weighting
    (list(range(0, 3001, 100)), False),                # 30 b-values: not a few shells
    ([0, 900, 950, 1000, 1050, 1100], False),          # one group 200 wide
])
def test_bvals_are_shelled(bvals, expected):
    assert bvals_are_shelled(np.array(bvals)) is expected


def _node(tmp_path, bvals, setting=None):
    f = tmp_path / "dwi.bval"
    np.savetxt(f, np.array(bvals, dtype=float)[None], fmt="%f")
    eddy = {} if setting is None else {"data_is_shelled": setting}
    return create_eddy_node({"diffusion": {"eddy": eddy}}, bval_file=f)


def test_auto_sets_flag_for_ge_noddi(tmp_path):
    assert _node(tmp_path, GE_NODDI).inputs.is_shelled is True


def test_auto_leaves_flag_off_for_unshelled(tmp_path):
    assert _node(tmp_path, list(range(0, 3001, 100))).inputs.is_shelled is not True


def test_config_overrides_auto(tmp_path):
    assert _node(tmp_path, list(range(0, 3001, 100)), True).inputs.is_shelled is True
    assert _node(tmp_path, GE_NODDI, False).inputs.is_shelled is not True


def test_no_bval_file_leaves_flag_off():
    assert create_eddy_node({}).inputs.is_shelled is not True
