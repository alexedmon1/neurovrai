"""connectome.results: edgewise, NBS and graph-metric analysis folders, from the runners.

A study's connectome folder is written by hand (fc_matrix.npy, fc_roi_names.txt and
fc_summary.json per subject; node and global metrics per subject). The analysis.json half
needs the optional Lumière; the tables are written either way.
"""
import json
import logging

import numpy as np
import pandas as pd
import pytest

from neurovrai.connectome import batch_graph_metrics as bgm
from neurovrai.connectome import batch_group_statistics as bgs
from neurovrai.connectome import results as CR
from neurovrai.connectome.group_analysis import compute_group_difference, compute_network_based_statistic

ROIS = [f"ROI{i}" for i in range(6)]
LOG = logging.getLogger("test")


def _mats(rng, n, shift=0.0):
    m = rng.normal(0.3, 0.1, (n, 6, 6))
    m = (m + m.transpose(0, 2, 1)) / 2
    for a, b in ((0, 1), (0, 2)):
        m[:, a, b] += shift
        m[:, b, a] += shift
    return m


def _study(tmp_path, n_a=12, n_b=10, names=ROIS):
    rng = np.random.default_rng(0)
    mats = np.concatenate([_mats(rng, n_a, 0.3), _mats(rng, n_b)])
    ids = [f"sub-{i:02d}" for i in range(n_a + n_b)]
    for sid, m in zip(ids, mats):
        d = tmp_path / "connectome" / "functional" / sid / "schaefer200"
        d.mkdir(parents=True)
        np.save(d / "fc_matrix.npy", m)
        (d / "fc_roi_names.txt").write_text("\n".join(names) + "\n")
        (d / "fc_summary.json").write_text(json.dumps({"fisher_z": True}))
    return ids[:n_a], ids[n_a:]


def _check(folder):
    lumiere = pytest.importorskip("lumiere")
    (rep,) = lumiere.check(folder)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    return json.loads((folder / "analysis.json").read_text())


def test_edges_are_the_upper_triangle_with_the_t_tests_numbers():
    rng = np.random.default_rng(1)
    a, b = _mats(rng, 12, 0.3), _mats(rng, 10)
    res = compute_group_difference(a, b)
    t = CR.edge_table(res, ROIS, group_a="patients", group_b="controls")
    assert len(t) == 15 and t.element.iloc[0] == "ROI0 -- ROI1"
    row = t.set_index("element").loc["ROI0 -- ROI2"]
    x, y = a[:, 0, 2], b[:, 0, 2]
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    assert row.effect_size == pytest.approx((x.mean() - y.mean()) / sp)      # pooled-SD d
    assert row.effect_ci_low < row.effect_size < row.effect_ci_high
    assert row.p_value >= row.p_uncorrected and row.significant              # BH over 15 edges
    assert row.estimate == pytest.approx(x.mean() - y.mean()) and row.df == 20


def test_group_comparison_writes_an_edgewise_folder(tmp_path):
    g1, g2 = _study(tmp_path)
    res = bgs.run_group_comparison(tmp_path, "schaefer200", g1, g2, "patients", "controls",
                                   paired=False, alpha=0.05, logger=LOG)
    out = tmp_path / "connectome" / "group_statistics" / "schaefer200" / "group_comparison"
    edges = pd.read_csv(out / "edges.csv")
    assert len(edges) == 15 and res["n_significant_edges"] == edges.significant.sum() > 0
    a = _check(out)
    assert a["id"] == "func/connectome/schaefer200_patients_gt_controls"
    assert a["inference"]["correction"]["method"] == "BH" and a["design"]["groups"] == {"patients": 12,
                                                                                          "controls": 10}
    assert json.loads((out / "edges.json").read_text())["mean_a"]["Units"] == "Fisher z"


def test_nbs_writes_its_components_and_their_edges(tmp_path):
    g1, g2 = _study(tmp_path)
    bgs.run_nbs_analysis(tmp_path, "schaefer200", g1, g2, "patients", "controls", threshold=3.0,
                         n_permutations=200, alpha=0.05, logger=LOG, seed=1)
    out = tmp_path / "connectome" / "group_statistics" / "schaefer200" / "nbs"
    comps = pd.read_csv(out / "components.csv")
    edges = pd.read_csv(out / "component_edges.csv")
    assert len(comps) == 1 and comps.n_edges.iloc[0] == len(edges) == 2
    assert set(edges.element) == {"ROI0 -- ROI1", "ROI0 -- ROI2"} and (edges.stat > 3).all()
    k = comps.p_value.iloc[0] * 201                            # (1 + count) / (1 + 200): never 0
    assert k == pytest.approx(round(k)) and round(k) >= 1 and comps.significant.iloc[0]
    a = _check(out)
    assert a["analysis_type"] == "nbs" and a["inference"]["n_permutations"] == 200
    assert not any("not seeded" in c for c in a["caveats"])


def test_nbs_is_repeatable_with_a_seed():
    rng = np.random.default_rng(2)
    a, b = _mats(rng, 8, 0.15), _mats(rng, 8)
    p1 = compute_network_based_statistic(a, b, threshold=2.0, n_permutations=100, seed=5)["component_pvalues"]
    p2 = compute_network_based_statistic(a, b, threshold=2.0, n_permutations=100, seed=5)["component_pvalues"]
    assert p1 == p2 and all(p > 0 for p in p1)


def test_subjects_with_different_rois_get_no_folder(tmp_path, caplog):
    g1, g2 = _study(tmp_path)
    other = tmp_path / "connectome" / "functional" / g2[0] / "schaefer200" / "fc_roi_names.txt"
    other.write_text("\n".join(reversed(ROIS)) + "\n")
    bgs.run_group_comparison(tmp_path, "schaefer200", g1, g2, "patients", "controls",
                             paired=False, alpha=0.05, logger=LOG)
    out = tmp_path / "connectome" / "group_statistics" / "schaefer200" / "group_comparison"
    assert not (out / "edges.csv").exists() and "missing or differ" in caplog.text


def test_graph_metrics_are_descriptives(tmp_path):
    atlas_dir = tmp_path / "schaefer200"
    rng = np.random.default_rng(3)
    for s in range(4):
        d = atlas_dir / f"sub-{s:02d}"
        d.mkdir(parents=True)
        pd.DataFrame({"roi": ROIS, "degree": rng.integers(1, 5, 6), "strength": rng.random(6),
                      "clustering_coefficient": rng.random(6), "betweenness_centrality": rng.random(6)}
                     ).to_csv(d / "node_metrics.csv", index=False)
        (d / "global_metrics.json").write_text(json.dumps({
            "global_efficiency": 0.5, "characteristic_path_length": 2.0, "transitivity": 0.4,
            "mean_degree": 3.0, "n_hubs_degree": 1}))
    bgm.compute_group_averages(tmp_path, "schaefer200", LOG, threshold=0.3)
    glob = pd.read_csv(atlas_dir / "group_global_metrics.csv")
    assert "global_efficiency" in set(glob.metric) and (glob.n == 4).all()
    a = _check(atlas_dir)
    assert a["role"] == "descriptive" and a["effect"]["measure"] is None
    assert a["measures"] == ["degree", "clustering", "betweenness", "global_efficiency"]
