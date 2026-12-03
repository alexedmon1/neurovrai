"""tbss.run_tbss_stats: the runner reaches randomise with the copied design, and ends with an
analysis folder when the design has its record.

No FSL: randomise is replaced by a run written by hand (test_results_producer's), FSL's cluster
reports by a stub, and the JHU atlas by a two-label one. The analysis.json half needs the
optional Lumière; the tables are written either way.
"""
import json

import numpy as np
import pandas as pd
import pytest

from neurovrai.analysis import results as R
from neurovrai.analysis.tbss import run_tbss_stats as rts
from neurovrai.analysis.stats.readout import Atlas

from .test_results_producer import LEVELS, SHAPE, _neuroaider_design, _run, _save


def _prepared(root, ids, metric="MD"):
    """prepare_tbss's layout: the manifest and subject list, stats/all_<metric>_skeletonised."""
    (root / "stats").mkdir(parents=True)
    (root / "subject_manifest.json").write_text(json.dumps(
        {"analysis_type": "TBSS", "metric": metric, "subjects_included": len(ids)}))
    (root / "subject_list.txt").write_text("\n".join(ids) + "\n")
    mask = np.zeros(SHAPE, bool)
    mask[1:7, 1:6, 1:4] = True
    _save(root / "stats" / "mean_FA_skeleton_mask.nii.gz", mask)
    _save(root / "stats" / f"all_{metric}_skeletonised.nii.gz", np.zeros(SHAPE + (len(ids),)))
    return mask


@pytest.fixture
def no_fsl(monkeypatch, tmp_path):
    """randomise writes a run by hand; cluster reports and the JHU atlas are stubbed."""
    rng = np.random.default_rng(0)
    seen = {}

    def fake_randomise(input_file, design_mat, contrast_con, output_dir, mask, **kw):
        seen.update(input=input_file, design_mat=design_mat, tfce_2d=kw.get("tfce_2d"))
        X = np.loadtxt(design_mat, skiprows=3)
        C = np.loadtxt(contrast_con, comments="/")
        _run(output_dir, input_file, X, C, np.asarray(
            __import__("nibabel").load(str(mask)).get_fdata(), bool), rng)
        return {"elapsed_time": 0.0}

    monkeypatch.setattr(rts, "run_randomise", fake_randomise)
    monkeypatch.setattr(rts, "summarize_results", lambda *a, **k: {})
    monkeypatch.setattr(rts, "generate_reports_for_all_contrasts", lambda **k: {"reports": []})
    monkeypatch.setattr(R, "fsl_atlas", lambda *a, **k: Atlas(
        np.ones(SHAPE, np.int32), {1: "Tract"}, {1: "L"}))
    fsldir = tmp_path / "fsl"
    (fsldir / "data" / "standard").mkdir(parents=True)
    _save(fsldir / "data" / "standard" / "FMRIB58_FA_1mm.nii.gz", np.ones(SHAPE))
    monkeypatch.setenv("FSLDIR", str(fsldir))
    return seen


def test_the_runner_reaches_randomise_and_writes_its_analysis_folder(tmp_path, no_fsl):
    design = tmp_path / "design"
    ids, group, X = _neuroaider_design(design)
    R.load_design_record(design, LEVELS)                     # writes design.json beside it
    prepared = tmp_path / "tbss"
    _prepared(prepared, ids)
    out = tmp_path / "MD_model1"

    res = rts.run_tbss_statistical_analysis(prepared, design, out, n_permutations=50,
                                            analysis_name="mriglu")
    assert res["success"]
    assert no_fsl["input"] == prepared / "stats" / "all_MD_skeletonised.nii.gz"
    assert no_fsl["design_mat"] == out / "design.mat" and no_fsl["tfce_2d"] is True
    tests = pd.read_csv(out / "tests.csv")
    assert set(tests.metric) == {"MD"} and len(tests) == 3
    if res["results_report"] is not None:                    # Lumière installed
        assert res["results_report"].ok, res["results_report"].errors
        a = json.loads((out / "analysis.json").read_text())
        assert a["id"] == "dwi/tbss/mriglu" and a["inference"]["method"].startswith("FSL randomise, 2-D TFCE")


def test_without_a_design_record_the_run_still_finishes(tmp_path, no_fsl, caplog):
    design = tmp_path / "design"
    ids, *_ = _neuroaider_design(design)                     # no design.json
    prepared = tmp_path / "tbss"
    _prepared(prepared, ids)
    res = rts.run_tbss_statistical_analysis(prepared, design, tmp_path / "out")
    assert res["success"] and res["results_report"] is None
    assert "no design.json" in caplog.text
    assert not (tmp_path / "out" / "tests.csv").exists()


def test_a_metric_is_never_read_from_another_metrics_file(tmp_path):
    design = tmp_path / "design"
    ids, *_ = _neuroaider_design(design)
    prepared = tmp_path / "tbss"
    _prepared(prepared, ids, metric="MD")
    (prepared / "stats" / "all_MD_skeletonised.nii.gz").rename(prepared / "stats" / "all_FA_skeletonised.nii.gz")
    with pytest.raises(FileNotFoundError, match="all_MD_skeletonised"):
        rts.validate_prepared_data(prepared)


def test_the_glm_path_is_refused(tmp_path):
    with pytest.raises(ValueError, match="randomise only"):
        rts.run_tbss_statistical_analysis(tmp_path, tmp_path, tmp_path / "o", method="glm")
