"""stats.cluster_report: FSL cluster on the significant voxels only, and its output parsed.

The first two tests replace subprocess.run with FSL's own output format; the last runs FSL's
``cluster`` when it is installed.
"""
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest

from neurovrai.analysis.stats import cluster_report as cr

#: FSL cluster's stdout: tab-separated, and the column names have spaces in them
FSL_OUT = ("Cluster Index\tVoxels\tMAX\tMAX X (mm)\tMAX Y (mm)\tMAX Z (mm)\tCOG X (mm)\tCOG Y (mm)\tCOG Z (mm)\n"
           "2\t64\t4\t10\t4\t4\t7\t7\t7\n"
           "1\t27\t3\t28\t24\t24\t26\t26\t26\n")


def _maps(tmp_path):
    """A t map with a significant block (t 4), a significant block of smaller t (3), and a
    block of large t that is not significant (t 5, corrected p 0.2)."""
    t = np.zeros((20, 20, 20), np.float32)
    corrp = np.zeros_like(t)
    t[2:6, 2:6, 2:6], corrp[2:6, 2:6, 2:6] = 4, 0.99
    t[12:15, 12:15, 12:15], corrp[12:15, 12:15, 12:15] = 3, 0.96
    t[8:10, 8:10, 8:10], corrp[8:10, 8:10, 8:10] = 5, 0.80
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(t, aff), tmp_path / "tstat1.nii.gz")
    nib.save(nib.Nifti1Image(corrp, aff), tmp_path / "corrp1.nii.gz")
    return tmp_path / "tstat1.nii.gz", tmp_path / "corrp1.nii.gz"


def test_fsl_output_is_parsed_by_tab():
    df = cr.parse_cluster_output(FSL_OUT)
    assert list(df["Voxels"]) == [64, 27]
    assert list(df["MAX X (mm)"]) == [10, 28]
    assert "Cluster Index" in df.columns


def test_cluster_is_run_on_the_significant_voxels_only(tmp_path, monkeypatch):
    stat, corrp = _maps(tmp_path)
    seen = {}

    def fake_run(cmd, *args, **kwargs):
        seen["cmd"] = cmd
        arg = dict(c[2:].split("=", 1) for c in cmd[1:] if "=" in c)
        seen["in"] = np.asarray(nib.load(arg["in"]).get_fdata())
        seen["thresh"] = float(arg["thresh"])
        return subprocess.CompletedProcess(cmd, 0, FSL_OUT, "")

    monkeypatch.setattr(cr.subprocess, "run", fake_run)
    df = cr.run_fsl_cluster(stat, corrp, threshold=0.95, min_cluster_size=2, output_dir=tmp_path / "out")
    assert len(df) == 2
    assert "--minextent=2" in seen["cmd"] and not any(c.startswith("--min=") for c in seen["cmd"])
    kept = seen["in"] >= seen["thresh"]
    assert kept.sum() == 64 + 27                      # both significant blocks, nothing else
    assert not kept[8:10, 8:10, 8:10].any()           # the large, non-significant t is left out
    assert seen["in"][3, 3, 3] == 4                   # each voxel keeps its own t for the peak


@pytest.mark.skipif(shutil.which("cluster") is None, reason="FSL's cluster is not installed")
def test_with_fsl(tmp_path):
    stat, corrp = _maps(tmp_path)
    df = cr.run_fsl_cluster(stat, corrp, threshold=0.95, min_cluster_size=2, output_dir=tmp_path / "out")
    assert sorted(df["Voxels"]) == [27, 64]
    assert sorted(df["MAX"]) == [3, 4]
