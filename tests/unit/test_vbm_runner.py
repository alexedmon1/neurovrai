"""anat.vbm_workflow.run_vbm_analysis: both paths run past randomise / the GLM, and randomise
ends with an analysis folder when the design has its record.

No FSL: randomise writes a run by hand (test_results_producer's), the cluster report and the
Harvard-Oxford atlas are stubbed. The GLM path runs nilearn on a tiny volume.
"""
import json

import numpy as np
import pandas as pd
import pytest

from neurovrai.analysis import results as R
from neurovrai.analysis.anat import vbm_workflow as vbm
from neurovrai.analysis.stats import enhanced_cluster_report as ecr
from neurovrai.analysis.stats.readout import Atlas

from .test_results_producer import LEVELS, SHAPE, _neuroaider_design, _run, _save


def _prepared(tmp_path, ids):
    """prepare_vbm_data's layout: vbm_info.json, the merged 4-D file and the group mask."""
    vbm_dir = tmp_path / "vbm"
    vbm_dir.mkdir()
    mask = np.zeros(SHAPE, bool)
    mask[1:7, 1:6, 1:4] = True
    rng = np.random.default_rng(3)
    _save(vbm_dir / "GM_mask.nii.gz", mask)
    _save(vbm_dir / "GM_merged.nii.gz", rng.normal(0.5, 0.1, SHAPE + (len(ids),)) * mask[..., None])
    _save(vbm_dir / "template.nii.gz", np.ones(SHAPE))
    (vbm_dir / "vbm_info.json").write_text(json.dumps({
        "tissue_type": "GM", "merged_file": str(vbm_dir / "GM_merged.nii.gz"),
        "mask_file": str(vbm_dir / "GM_mask.nii.gz"), "reference": str(vbm_dir / "template.nii.gz"),
        "processed_subjects": ids}))
    return vbm_dir, mask


@pytest.fixture
def no_fsl(monkeypatch):
    rng = np.random.default_rng(0)
    seen = {}

    def fake_randomise(input_file, design_mat, contrast_con, mask, output_dir, **kw):
        seen.update(tfce_2d=kw.get("tfce_2d"))
        import nibabel as nib
        X = np.loadtxt(design_mat, skiprows=3)
        C = np.loadtxt(contrast_con, comments="/")
        _run(output_dir, input_file, X, C, np.asarray(nib.load(str(mask)).get_fdata(), bool), rng,
             flags="-n 500 -T")
        return {"elapsed_time": 0.0}

    monkeypatch.setattr(vbm, "run_randomise", fake_randomise)
    monkeypatch.setattr(ecr, "create_enhanced_cluster_report",
                        lambda **k: seen.setdefault("reports", []).append(k["contrast_name"]) or
                        {"report_html": "r.html"})
    monkeypatch.setattr(R, "harvard_oxford", lambda *a: Atlas(np.ones(SHAPE, np.int32), {1: "Cortex"}, {1: "L"}))
    return seen


def test_randomise_runs_through_and_writes_its_analysis_folder(tmp_path, no_fsl):
    design = tmp_path / "design"
    ids, *_ = _neuroaider_design(design)
    R.load_design_record(design, LEVELS)
    vbm_dir, _ = _prepared(tmp_path, ids)

    res = vbm.run_vbm_analysis(vbm_dir, design, n_permutations=50, analysis_name="mriglu")
    assert no_fsl["tfce_2d"] is False                         # volumetric: 3-D TFCE
    assert no_fsl["reports"] == ["mriglu_positive", "mriglu_negative", "age_positive"]
    assert res["contrasts"] == no_fsl["reports"]
    tests = pd.read_csv(vbm_dir / "stats" / "tests.csv")
    assert set(tests.metric) == {"GM"} and len(tests) == 3
    if res["analysis_folder"] is not None:                    # Lumière installed
        assert res["analysis_folder"] == "conforms"
        a = json.loads((vbm_dir / "stats" / "analysis.json").read_text())
        assert a["id"] == "anat/vbm/mriglu" and a["inference"]["method"].startswith("FSL randomise, 3-D TFCE")


def test_the_glm_path_runs(tmp_path, no_fsl):
    design = tmp_path / "design"
    ids, *_ = _neuroaider_design(design)
    vbm_dir, _ = _prepared(tmp_path, ids)
    res = vbm.run_vbm_analysis(vbm_dir, design, method="glm")
    assert res["glm_dir"] and "glm_summary" in res
    assert res["contrasts"] == ["mriglu_positive", "mriglu_negative", "age_positive"]
