"""Read-out of a randomise run: every test with its effect, clusters with named regions.

Synthetic: a one-slice "skeleton" in an 8x6x4 volume, two labelled regions (L, R),
12 subjects in two groups, a planted effect in a block spanning both hemispheres,
and hand-written randomise outputs (no FSL needed). Ported from neurofaune's tests
with its read-out (4584beb), which neurovrai now keeps its own copy of. Tests that
write the results files need the optional Lumière and skip without it.
"""
import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from neurovrai.analysis.stats import readout as ro

SHAPE = (8, 6, 4)
AFFINE = np.diag([0.5, 0.5, 0.5, 1.0])
VOX_MM3 = 0.125


def _save(path, data):
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), AFFINE), str(path))
    return path


def _vest(path, M, header):
    with open(path, "w") as fh:
        fh.write("".join(header))
        fh.write(f"/NumWaves {M.shape[1]}\n/NumPoints {M.shape[0]}\n/Matrix\n" if "con" not in path.name
                 else f"/NumWaves {M.shape[1]}\n/NumContrasts {M.shape[0]}\n/Matrix\n")
        fh.writelines(" ".join(f"{v:g}" for v in row) + "\n" for row in M)
    return path


@pytest.fixture
def run(tmp_path):
    """A complete randomise run on disk; returns its paths and the planted truth."""
    rng = np.random.default_rng(0)
    mask = np.zeros(SHAPE, bool)
    mask[1:7, 1:6, 2] = True                                    # 30 skeleton voxels
    block = np.zeros(SHAPE, bool)
    block[2:6, 1:4, 2] = True                                   # 12 voxels, i=2..5 -> both hemispheres
    lone = (6, 5, 2)                                             # two rows clear of the block

    parc = np.zeros(SHAPE, np.int32)
    parc[:4][mask[:4]] = 1
    parc[4:][mask[4:]] = 2
    atlas = ro.Atlas(parc, {1: "Tract.L", 2: "Tract.R"}, {1: "L", 2: "R"})

    n = 12
    group = np.array([1] * 6 + [0] * 6)                          # 1 = A, 0 = B
    data = rng.normal(0, 1, SHAPE + (n,))
    data[block] += 2.0 * group                                   # A higher in the block
    data[~mask] = 0
    rd = tmp_path / "rand"
    rd.mkdir()
    _save(rd / "data.nii.gz", data)
    _save(rd / "mask.nii.gz", mask)
    X = np.column_stack([group, 1 - group]).astype(float)
    C = np.array([[1.0, -1.0], [-1.0, 1.0]])
    _vest(rd / "design.mat", X, [])
    _vest(rd / "design.con", C, ["/ContrastName1 A>B\n", "/ContrastName2 B>A\n"])
    (rd / "design_summary.json").write_text(json.dumps({"columns": ["A", "B"], "contrasts": ["A>B", "B>A"]}))

    a, b = data[..., group == 1], data[..., group == 0]
    sp = np.sqrt((a.var(-1, ddof=1) + b.var(-1, ddof=1)) / 2)
    t = np.where(mask, (a.mean(-1) - b.mean(-1)) / (sp * np.sqrt(2 / 6) + 1e-12), 0)
    corrp1 = np.where(block, 0.99, 0.5) * mask
    p1 = np.where(block, 0.995, 0.5) * mask
    p1[lone] = 0.97
    for c, (tt, cp, pp) in enumerate([(t, corrp1, p1), (-t, 0.1 * mask, 0.2 * mask)], start=1):
        _save(rd / f"randomise_tstat{c}.nii.gz", tt)
        _save(rd / f"randomise_tfce_corrp_tstat{c}.nii.gz", cp)
        _save(rd / f"randomise_tfce_p_tstat{c}.nii.gz", pp)
    return {"dir": rd, "atlas": atlas, "mask": mask, "block": block, "data": data,
            "group": group, "t": t, "X": X, "tmp": tmp_path}


def _read(run, **kw):
    rd = run["dir"]
    return ro.read_randomise(rd, rd / "data.nii.gz", rd / "design.mat", rd / "mask.nii.gz",
                             atlas=run["atlas"], **kw)


def _pooled_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


# ------------------------------------------------------------------ tests ---
def test_every_contrast_is_a_row_null_included(run):
    tests, _ = _read(run)
    assert list(tests.contrast_name) == ["A>B", "B>A"]
    assert list(tests.tested_direction) == ["A > B", "B > A"]
    assert tests.significant_fwe.tolist() == [True, False]
    assert tests.n_vox_fwe.tolist() == [int(run["block"].sum()), 0]
    assert (tests.n == 12).all() and (tests.df == 10).all()
    assert tests.mask_voxels.iloc[0] == int(run["mask"].sum())


def test_whole_mask_effect_is_unselected_and_signed_by_contrast(run):
    tests, _ = _read(run)
    m = run["data"][run["mask"]].mean(axis=0)
    d = _pooled_d(m[run["group"] == 1], m[run["group"] == 0])
    assert tests.whole_d.iloc[0] == pytest.approx(d)
    assert tests.whole_d_raw.iloc[0] == pytest.approx(d)       # no covariates: GLM d == raw d
    assert tests.whole_d.iloc[1] == pytest.approx(-d)
    assert tests.whole_d_ci_low.iloc[0] < d < tests.whole_d_ci_high.iloc[0]
    assert tests.whole_d_ci_low.iloc[1] == pytest.approx(-tests.whole_d_ci_high.iloc[0])
    # the null contrast still says which way the data went
    assert tests.whole_observed_direction.tolist() == ["A > B", "A > B"]
    assert tests.whole_mean_pos.iloc[0] == pytest.approx(m[run["group"] == 1].mean())


def test_cluster_extent_location_and_named_regions(run):
    _, cl = _read(run)
    assert len(cl) == 1
    c = cl.iloc[0]
    assert c.n_voxels == run["block"].sum()
    assert c.mm3 == pytest.approx(run["block"].sum() * VOX_MM3)
    assert set(c.regions.split("; ")) == {"Tract.L:6", "Tract.R:6"}
    assert c.crosses_midline and c.n_regions == 2
    assert c.peak_region in {"Tract.L", "Tract.R"}
    peak = run["t"][run["block"]].max()
    assert c.peak_t == pytest.approx(peak, rel=1e-5)
    assert c.effect_selected
    m = run["data"][run["block"]].mean(axis=0)
    assert c.d_raw == pytest.approx(_pooled_d(m[run["group"] == 1], m[run["group"] == 0]))


def test_uncorrected_cluster_definition_and_minimum_size(run):
    _, cl = _read(run, cluster_on="uncorrected")
    assert sorted(cl[cl.contrast == 1].n_voxels) == [1, 12]     # the lone voxel is its own cluster
    _, cl = _read(run, cluster_on="uncorrected", min_cluster_size=2)
    assert cl[cl.contrast == 1].n_voxels.tolist() == [12]
    tests, _ = _read(run, cluster_on="uncorrected", min_cluster_size=2)
    assert "uncorrected p < 0.05" in tests.cluster_definition.iloc[0]


def test_uncorrected_clusters_need_uncorrected_maps(run):
    for f in run["dir"].glob("randomise_tfce_p_tstat*"):
        f.unlink()
    tests, _ = _read(run)                                       # FWE read-out still works
    assert tests.n_vox_uncorr.isna().all()
    with pytest.raises(FileNotFoundError, match="--uncorrp"):
        _read(run, cluster_on="uncorrected")


def test_contrast_count_must_match_the_design(run):
    (run["dir"] / "randomise_tstat2.nii.gz").unlink()
    with pytest.raises(ValueError, match="1 t-stat maps but 2 contrasts"):
        _read(run)


def test_atlas_must_share_the_mask_space(run):
    bad = ro.Atlas(np.zeros((3, 3, 3), np.int32))
    rd = run["dir"]
    with pytest.raises(ValueError, match="atlas shape"):
        ro.read_randomise(rd, rd / "data.nii.gz", rd / "design.mat", rd / "mask.nii.gz", atlas=bad)


# ---------------------------------------------------------- design / effect ---
def test_describe_contrast_states_direction_in_design_terms():
    X = np.column_stack([np.ones(6), [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], np.linspace(-1, 1, 6)])
    cols = ["mean", "ctl", "cpz", "age"]
    assert ro.describe_contrast(np.array([0, -1, 1, 0]), X, cols)["tested"] == "cpz > ctl"
    assert ro.describe_contrast(np.array([-1, 0, 0, 0]), X, cols)["tested"] == "mean < 0"
    assert ro.describe_contrast(np.array([0, 0, 0, 1]), X, cols)["tested"] == "positive coefficient of age"
    general = ro.describe_contrast(np.array([0, 1, 1, 0]), X, cols)
    assert general["kind"] == "general" and general["tested"] == "+1*ctl +1*cpz > 0"


def test_one_sample_with_centred_covariate():
    rng = np.random.default_rng(1)
    batch = np.array([0] * 5 + [1] * 5, float)
    y = rng.normal(0.3, 1, 10) + 0.8 * batch
    X = np.column_stack([np.ones(10), batch - batch.mean()])
    c = np.array([1.0, 0.0])
    eff = ro.contrast_effect(y, X, c, ro.describe_contrast(c, X, ["mean", "batch"]))
    assert eff["estimate"] == pytest.approx(y.mean())          # centred covariate leaves the mean
    assert eff["d_raw"] == pytest.approx(y.mean() / y.std(ddof=1))
    assert abs(eff["d"]) > abs(eff["d_raw"])                    # batch variance left the error term
    assert eff["effect_df"] == 8


def test_ci_matches_large_sample_normal_approximation():
    n1 = n2 = 2000
    d, v = 0.3, 1 / n1 + 1 / n2
    lo, hi = ro._d_ci(d / np.sqrt(v), n1 + n2 - 2, v, 0.95)
    se = np.sqrt(v + d ** 2 / (2 * (n1 + n2)))
    assert lo == pytest.approx(d - 1.96 * se, abs=2e-3)
    assert hi == pytest.approx(d + 1.96 * se, abs=2e-3)


def test_ci_survives_scipy_nan_tails():
    """scipy's nct.cdf is NaN in far tails (seen at t=-3, df=32); the bound must still solve."""
    lo, hi = ro._d_ci(-3.0, 32, 0.1, 0.95)
    assert np.isfinite(lo) and np.isfinite(hi) and lo < -3.0 * np.sqrt(0.1) < hi


def test_design_names_fall_back_to_design_con_then_defaults(tmp_path):
    _vest(tmp_path / "design.con", np.eye(2), ["/ContrastName1 up\n", "/ContrastName2 down\n"])
    cols, cons = ro.design_names(tmp_path, 2, 2)
    assert cols == ["EV1", "EV2"] and cons == ["up", "down"]


def test_design_record_names_the_columns_and_says_what_each_contrast_tests(run):
    """A design.json beside the design (design records) is the first
    source of names, and each test row carries the record's sentence."""
    from neurovrai.analysis.stats import design_record as dr
    rd = run["dir"]
    dr.write_design(rd, run["X"], [("drug", "1 if the animal got the drug", "group"),
                                   ("vehicle", "1 if the animal got vehicle", "group")],
                    [{"name": "drug>vehicle", "vector": [1, -1], "test_kind": "two_group",
                      "tests": "drug mean > vehicle mean", "group_a": "drug", "group_b": "vehicle"},
                     {"name": "vehicle>drug", "vector": [-1, 1], "test_kind": "two_group",
                      "tests": "vehicle mean > drug mean", "group_a": "vehicle", "group_b": "drug"}],
                    summary="Does the drug change FA?", groups={"drug": 6, "vehicle": 6},
                    rows=[f"sub-{i}" for i in range(12)])
    tests, _ = _read(run)
    assert tests.contrast_name.tolist() == ["drug>vehicle", "vehicle>drug"]
    assert tests.contrast_tests.tolist() == ["drug mean > vehicle mean", "vehicle mean > drug mean"]
    assert "drug" in tests.tested_direction.iloc[0]


def test_without_a_record_contrast_tests_is_empty(run):
    tests, _ = _read(run)
    assert tests.contrast_tests.isna().all()


# ----------------------------------------------------------- results files ---
def test_a_template_on_another_grid_is_not_listed(run, tmp_path):
    pytest.importorskip("lumiere")
    from neurovrai.analysis.stats.readout_results import write_readout_results

    out = tmp_path / "an"
    rd = out / "randomise_FA"
    rd.mkdir(parents=True)
    for f in run["dir"].glob("randomise_*"):
        (rd / f.name).write_bytes(f.read_bytes())
    tests, clusters = _read(run, labels={"metric": "FA"})
    other = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((5, 5, 5), np.float32), AFFINE), str(other))
    rep = write_readout_results(out, tests, clusters, analysis_id="dwi/tbss/x", title="x", description="x",
                                analysis_type="tbss", modality="dwi", measure_column="metric", measures=["FA"],
                                run_dirs={"FA": rd}, n_permutations=10, alpha=0.05, mask_name="mask",
                                space="S", inference="2-D TFCE", mask=run["dir"] / "mask.nii.gz",
                                background=other, strict=True)
    assert rep.ok
    kinds = {m["kind"] for m in json.loads((out / "analysis.json").read_text())["maps"]}
    assert "mask" in kinds and "background" not in kinds


def test_a_battery_of_runs_adopts_a_folder_in_place(run, tmp_path):
    """Several runs per measure (one per facet), named tables beside other tables."""
    lumiere = pytest.importorskip("lumiere")
    from neurovrai.analysis.stats.readout_results import write_readout_results

    check = lumiere.check

    out = tmp_path / "battery"
    parts = []
    for facet in ("p60", "p90"):
        rd = out / facet / "FA"
        rd.mkdir(parents=True)
        for f in run["dir"].glob("randomise_*"):
            (rd / f.name.replace("randomise_", "rand_")).write_bytes(f.read_bytes())
        tests, clusters = ro.read_randomise(rd, run["dir"] / "data.nii.gz", run["dir"] / "design.mat",
                                            run["dir"] / "mask.nii.gz", prefix="rand", atlas=run["atlas"],
                                            labels={"window": facet, "measure": "FA"})
        parts.append((tests, clusters))
    (out / "clusters.csv").write_text("someone,else\n1,2\n")          # a table the folder already had
    tests = pd.concat([t for t, _ in parts], ignore_index=True)
    clusters = pd.concat([c for _, c in parts], ignore_index=True)
    rep = write_readout_results(
        out, tests, clusters, analysis_id="dwi/tbss/battery", title="b", description="b", analysis_type="tbss", modality="dwi",
        measure_column="measure", measures=["FA"], facet_column="window", prefix="rand",
        run_dir_of=lambda r: out / r["window"] / r["measure"], n_permutations=10, alpha=0.05,
        mask_name="skeleton", space="S", inference="2-D TFCE", design={"n": 12, "groups": {"A": 6, "B": 6}},
        references=[{"label": "registration", "value": "H0"}], tests_file="readout_tests.csv",
        clusters_file="readout_clusters.csv", strict=True)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    assert (out / "clusters.csv").read_text() == "someone,else\n1,2\n"   # untouched
    a = json.loads((out / "analysis.json").read_text())
    assert {(m["facet"], m["kind"]) for m in a["maps"]} >= {("p60", "stat"), ("p90", "p_corrected")}
    assert a["design"]["groups"] == {"A": 6, "B": 6} and "records" not in a["design"]   # none on disk
    cols = json.loads((out / "readout_tests.json").read_text())
    assert cols["window"]["Standard"] == "facet"
    assert check(out)[0].ok


# ------------------------------------------------ minimum detectable effect (DUET #151) ---
def test_test_rows_carry_the_mde_and_cluster_rows_say_why_not(run):
    from neurovrai.analysis.stats import power

    tests, clusters = _read(run)
    m = run["data"][run["mask"]].mean(axis=0)
    a, b = m[run["group"] == 1], m[run["group"] == 0]
    se = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) * np.sqrt(2 / 6)
    assert tests.whole_se.tolist() == pytest.approx([se, se])
    assert tests.whole_mde.tolist() == pytest.approx([power.minimum_detectable_effect(se, 10)] * 2)
    assert (tests.whole_mde_note == "").all()
    assert (clusters.mde.isna()).all() and (clusters.mde_note == power.CLUSTER_NOTE).all()
    assert (clusters.mde_percent.isna()).all()


def test_the_written_folder_records_power_alpha_and_the_maps_note(run, tmp_path):
    pytest.importorskip("lumiere")
    from neurovrai.analysis.stats import power
    from neurovrai.analysis.stats.readout_results import write_readout_results

    out = tmp_path / "an"
    rd = out / "randomise_FA"
    rd.mkdir(parents=True)
    for f in run["dir"].glob("randomise_*"):
        (rd / f.name).write_bytes(f.read_bytes())
    tests, clusters = _read(run, labels={"metric": "FA"})
    rep = write_readout_results(out, tests, clusters, analysis_id="dwi/tbss/x", title="x", description="x",
                                analysis_type="tbss", modality="dwi", measure_column="metric", measures=["FA"],
                                run_dirs={"FA": rd}, n_permutations=10, alpha=0.05, mask_name="mask",
                                space="S", inference="2-D TFCE", caveats=["given"], strict=True)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    cols = json.loads((out / "tests.json").read_text())
    assert cols["whole_mde"]["Standard"] == "mde"
    assert (cols["whole_mde"]["Power"], cols["whole_mde"]["Alpha"]) == (0.8, 0.05)
    assert {cols[c]["Standard"] for c in ("whole_se", "whole_mde_percent", "whole_mde_note")} == \
        {"se", "mde_percent", "mde_note"}
    ccols = json.loads((out / "clusters.json").read_text())
    assert ccols["mde_note"]["Standard"] == "mde_note"
    caveats = json.loads((out / "analysis.json").read_text())["caveats"]
    assert caveats[0] == "given" and power.RANDOMISE_MAP_NOTE in caveats[1]


def test_generated_by_names_neurovrai_unless_told_otherwise(run, tmp_path):
    pytest.importorskip("lumiere")
    from neurovrai.analysis.stats.readout_results import write_readout_results

    out = tmp_path / "an"
    rd = out / "FA" / "randomise_output"
    rd.mkdir(parents=True)
    for f in run["dir"].glob("randomise_*"):
        (rd / f.name).write_bytes(f.read_bytes())
    tests, clusters = _read(run, labels={"metric": "FA"})
    kw = {"analysis_id": "dwi/tbss/x", "title": "x", "description": "x", "analysis_type": "tbss",
          "modality": "dwi", "measure_column": "metric", "measures": ["FA"], "run_dirs": {"FA": rd},
          "n_permutations": 10, "alpha": 0.05, "mask_name": "mask", "space": "S", "inference": "2-D TFCE",
          "strict": True}
    assert write_readout_results(out, tests, clusters, **kw).ok
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["generated_by"][0]["Name"] == "neurovrai"
    assert "neurofaune" not in {g["Name"] for g in prov["generated_by"]}

    producer = {"Name": "neurovrai", "Version": "0.2.0", "CommitID": "0d00766"}
    upstream = {"Name": "neurovrai", "Version": "0.2.0", "Stage": "preprocessing"}
    assert write_readout_results(out, tests, clusters, generated_by=[producer], derived_from=[upstream],
                                 **kw).ok
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["generated_by"][0] == producer and prov["derived_from"] == [upstream]


def test_without_lumiere_the_tables_are_written_and_the_log_says_how_to_add_the_rest(
        run, tmp_path, monkeypatch, caplog):
    from neurovrai.analysis.stats import readout_results as rr

    monkeypatch.setattr(rr, "lumiere_available", lambda: False)
    out = tmp_path / "an"
    rd = out / "randomise_FA"
    rd.mkdir(parents=True)
    tests, clusters = _read(run, labels={"metric": "FA"})
    with caplog.at_level("WARNING"):
        rep = rr.write_readout_results(out, tests, clusters, analysis_id="dwi/tbss/x", title="x",
                                       description="x", analysis_type="tbss", measure_column="metric",
                                       measures=["FA"], run_dirs={"FA": rd}, n_permutations=10, alpha=0.05,
                                       mask_name="mask", space="S", inference="2-D TFCE")
    assert rep is None
    assert (out / "tests.csv").exists() and (out / "clusters.csv").exists()
    assert not (out / "analysis.json").exists() and not (out / "tests.json").exists()
    assert "neurovrai[results]" in caplog.text
    assert rr.analysis_id("dwi", "tbss", "x") == "dwi/tbss/x"


def test_opposite_contrasts_are_declared_only_when_unambiguous():
    from neurovrai.analysis.stats.readout_results import _contrasts

    def tests(*rows):
        return pd.DataFrame([{"contrast_name": n, "contrast_vector": v, "tested_direction": n,
                              "contrast_tests": ""} for n, v in rows])

    record = {"contrasts": [{"name": "up", "test_kind": "two_group", "group_a": "A", "group_b": "B"},
                            {"name": "down", "test_kind": "two_group", "group_a": "B", "group_b": "A"}]}
    got = _contrasts(tests(("up", "1 -1"), ("down", "-1 1"), ("age", "0 0 1")), record)
    assert got[0] == {"id": "up", "label": "up", "kind": "contrast", "group_a": "A", "group_b": "B",
                      "opposite": "down"}
    assert got[1]["opposite"] == "up" and "opposite" not in got[2]
    # a name with other weights in another run, or two negations of one vector: no pair
    assert all("opposite" not in c for c in _contrasts(tests(("up", "1 -1"), ("up", "1 0 -1"), ("down", "-1 1")), None))
    assert all("opposite" not in c for c in _contrasts(tests(("up", "1 -1"), ("down", "-1 1"), ("down2", "-1 1")), None)
               if c["id"] == "up")


def test_a_contrast_worded_differently_by_run_gets_no_one_runs_label():
    from neurovrai.analysis.stats.readout_results import _contrasts

    def row(name, said, direction="mean > 0"):
        return {"contrast_name": name, "contrast_vector": "1", "tested_direction": direction,
                "contrast_tests": said}

    tests = pd.DataFrame([row("up", "FA rises from p60 to p90"), row("up", "MD rises from p60 to p90"),
                          row("same", "A > B"), row("same", "A > B"),
                          row("bare", "", "mean > 0"), row("bare", "", "mean > 0"),
                          row("w", "", "+1*a -0.5*b"), row("w", "", "+1*a -0.33*b")])
    got = {c["id"]: c.get("label") for c in _contrasts(tests, None)}
    assert got == {"up": None, "same": "A > B", "bare": "mean > 0", "w": None}
    # the caller's words win, for the contrasts it names
    got = {c["id"]: c.get("label") for c in _contrasts(tests, None, {"up": "rises", "same": "a over b"})}
    assert got == {"up": "rises", "same": "a over b", "bare": "mean > 0", "w": None}
