"""Analysis folders to the results specification (Lumière) for neurovrai's connectome analyses.

Three families (Lumière docs/RESULTS_PRODUCERS.md §4.3):

- :func:`write_edgewise_results` -- the edgewise group difference
  (``group_analysis.compute_group_difference``): an ``elements`` table, one row per edge of
  the upper triangle (``element`` = ``"A -- B"``), with the t, both p values (uncorrected and
  BH-FDR over the edges), the group means, d with its exact CI, and the MDE;
- :func:`write_nbs_results` -- the network-based statistic
  (``group_analysis.compute_network_based_statistic``): an ``elements`` table, one row per
  component (its size in edges, FWE p over components), and every edge of every component
  with its signed t (role ``other``);
- :func:`write_graph_descriptives` -- the graph metrics (``batch_graph_metrics``): group
  means and SDs per ROI and of the global metrics, ``descriptives`` only; there is no
  group test, so the effect is ``{measure: null, reason}``.

The tables are always written. Their column dictionaries, ``analysis.json`` and
``provenance.json`` need the optional results package, Lumière (``neurovrai[results]``);
without it the reason is logged and ``None`` returned. A folder that does not conform is
logged, not raised, unless ``strict``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovrai.analysis.stats.power import MDE_ALPHA, MDE_POWER

logger = logging.getLogger(__name__)

#: what a connectome analysis's rows are measured on, by its name in the measure vocabulary
FC = "FC"


def contrast_id(group_a: str, group_b: str) -> str:
    """``"<a>_gt_<b>"``: an identifier for the two-group contrast group_a > group_b."""
    def slug(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_").lower() or "group"
    return f"{slug(group_a)}_gt_{slug(group_b)}"


def _upper(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


def _edge_names(roi_names: Sequence[str], i: np.ndarray, j: np.ndarray) -> list[str]:
    return [f"{roi_names[a]} -- {roi_names[b]}" for a, b in zip(i, j)]


# ---------------------------------------------------------------------------- edgewise ---
def edge_table(results: Mapping[str, Any], roi_names: Sequence[str], *, group_a: str, group_b: str,
               paired: bool = False, measure: str = FC, ci_level: float = 0.95) -> pd.DataFrame:
    """One row per edge of the upper triangle from ``compute_group_difference``'s results.

    ``group_a`` is the first group passed to it: the difference and t are a - b. d is the
    t scaled to the test (pooled-SD d, t·sqrt(1/n_a + 1/n_b), for independent groups; dz,
    t/sqrt(n), for paired), with its exact 95% CI from the noncentral t.
    """
    from neurovrai.analysis.stats.readout import _d_ci

    n_rois = np.asarray(results["t_matrix"]).shape[0]
    if len(roi_names) != n_rois:
        raise ValueError(f"{len(roi_names)} ROI names for a {n_rois} x {n_rois} matrix")
    i, j = _upper(n_rois)
    n_a, n_b = int(results["n_subjects_group1"]), int(results["n_subjects_group2"])
    t = np.asarray(results["t_matrix"], float)[i, j]
    df = float(results["mde_df"])
    v = 1.0 / n_a if paired else 1.0 / n_a + 1.0 / n_b
    d = t * np.sqrt(v)
    ci = np.array([_d_ci(float(x), int(round(df)), v, ci_level) for x in t]) if len(t) else np.zeros((0, 2))
    alpha = float(results.get("alpha", 0.05))
    q = np.asarray(results["p_matrix_fdr"], float)[i, j]
    mde = np.asarray(results["mde_matrix"], float)[i, j]
    table = pd.DataFrame({
        "contrast": contrast_id(group_a, group_b),
        "contrast_label": f"{group_a} > {group_b}",
        "measure": measure,
        "element": _edge_names(roi_names, i, j),
        "source": [roi_names[a] for a in i],
        "target": [roi_names[b] for b in j],
        "test_kind": "two_group",
        "group_a": group_a,
        "group_b": group_b,
        **({"n": n_a} if paired else {"n_a": n_a, "n_b": n_b}),
        "mean_a": np.asarray(results["group1_mean"], float)[i, j],
        "mean_b": np.asarray(results["group2_mean"], float)[i, j],
        "estimate": np.asarray(results["difference_matrix"], float)[i, j],
        "se": np.asarray(results["se_matrix"], float)[i, j],
        "df": df,
        "stat": t,
        "effect_size": d,
        "effect_ci_low": ci[:, 0],
        "effect_ci_high": ci[:, 1],
        "p_uncorrected": np.asarray(results["p_matrix"], float)[i, j],
        "p_value": q,
        "significant": q < alpha,
        "mde": mde,
        "mde_note": np.where(np.isfinite(mde), "", "not computed: the edge has no variance"),
    })
    return table


def _edge_columns(*, paired: bool, units: str, alpha: float, n_edges: int, ci_level: float) -> dict:
    eff = "dz" if paired else "d"
    return {
        "contrast": {"Description": "the two-group contrast tested, group_a > group_b", "Standard": "contrast"},
        "contrast_label": {"Description": "the contrast in words", "Standard": "contrast_label"},
        "measure": {"Description": "the connectivity measure", "Standard": "measure"},
        "element": {"Description": "the edge, \"A -- B\" (undirected)", "Standard": "element",
                    "ElementName": "edge"},
        "source": {"Description": "the edge's first ROI (row of the matrix)"},
        "target": {"Description": "the edge's second ROI (column of the matrix)"},
        "test_kind": {"Description": "the kind of test", "Standard": "test_kind"},
        "group_a": {"Description": "the group higher when t is positive", "Standard": "group_a"},
        "group_b": {"Description": "the other group", "Standard": "group_b"},
        "n": {"Description": "subjects, each measured in both conditions (paired)", "Standard": "n"},
        "n_a": {"Description": "subjects in group_a", "Standard": "n_a"},
        "n_b": {"Description": "subjects in group_b", "Standard": "n_b"},
        "mean_a": {"Description": "group_a's mean of the edge", "Standard": "mean_a", "Units": units},
        "mean_b": {"Description": "group_b's mean of the edge", "Standard": "mean_b", "Units": units},
        "estimate": {"Description": "mean_a - mean_b", "Standard": "estimate", "Units": units},
        "se": {"Description": "standard error of the estimate, from the t-test run (pooled for "
                              "independent groups; SD of the differences / sqrt(n) for paired)",
               "Standard": "se"},
        "df": {"Description": "the t-test's degrees of freedom", "Standard": "df"},
        "stat": {"Description": "the edge's t", "Standard": "stat", "StatName": "t", "StatScope": "element"},
        "effect_size": {"Description": ("dz: t / sqrt(n), the mean difference over the SD of the "
                                        "differences" if paired else
                                        "Cohen's d with the pooled SD: t * sqrt(1/n_a + 1/n_b)"),
                        "Standard": "effect_size", "EffectMeasure": eff, "EffectScope": "edge"},
        "effect_ci_low": {"Description": "lower bound of d's CI (noncentral t, exact under normality)",
                          "Standard": "effect_ci_low", "CILevel": ci_level},
        "effect_ci_high": {"Description": "upper bound of d's CI", "Standard": "effect_ci_high",
                           "CILevel": ci_level},
        "p_uncorrected": {"Description": "the t-test's two-sided p", "Standard": "p_uncorrected"},
        "p_value": {"Description": f"Benjamini-Hochberg adjusted p over the {n_edges} edges",
                    "Standard": "p_value", "PKind": "fdr", "PScope": f"the {n_edges} edges"},
        "significant": {"Description": f"p_value < {alpha:g}", "Standard": "significant", "Alpha": alpha},
        "mde": {"Description": "the difference (in the measure's units) the edge's t-test detects with "
                               f"power {MDE_POWER:g} at two-sided alpha {MDE_ALPHA:g}, uncorrected",
                "Standard": "mde", "Power": MDE_POWER, "Alpha": MDE_ALPHA},
        "mde_note": {"Description": "empty where mde is given; otherwise why not", "Standard": "mde_note"},
    }


def write_edgewise_results(
    output_dir: Path,
    results: Mapping[str, Any],
    roi_names: Sequence[str],
    *,
    group_a: str,
    group_b: str,
    atlas: str,
    name: str,
    title: str | None = None,
    description: str | None = None,
    paired: bool = False,
    measure: str = FC,
    units: str = "Fisher z",
    modality: str = "func",
    inputs: Sequence[Mapping[str, Any]] = (),
    settings: Mapping[str, Any] | None = None,
    caveats: Sequence[str] = (),
    started: str | None = None,
    run: Mapping[str, Any] | str | None = None,
    ci_level: float = 0.95,
    strict: bool = False,
):
    """``compute_group_difference``'s results as an analysis folder: ``edges.csv`` (elements)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = edge_table(results, roi_names, group_a=group_a, group_b=group_b, paired=paired,
                       measure=measure, ci_level=ci_level)
    table.to_csv(output_dir / "edges.csv", index=False)
    alpha = float(results.get("alpha", 0.05))
    n_edges = len(table)
    n_a, n_b = int(results["n_subjects_group1"]), int(results["n_subjects_group2"])
    test = "paired t-test" if paired else "Student two-sample t-test (pooled variance)"
    analysis = {
        "id": _analysis_id(modality, "connectome", name),
        "title": title or f"Edgewise {measure}: {group_a} vs {group_b}",
        "description": description or f"Does {measure} differ between {group_a} and {group_b}, "
                                      f"edge by edge, over the {atlas} parcellation?",
        "analysis_type": "connectome", "modality": modality, "domain": "connectivity",
        "atlas": {"name": atlas}, "measures": [measure], "role": "exploratory",
        "design": {"n": n_a if paired else n_a + n_b,
                   **({} if paired else {"groups": {group_a: n_a, group_b: n_b}}),
                   "test_kinds": ["two_group"]},
        "contrasts": [{"id": contrast_id(group_a, group_b), "label": f"{group_a} > {group_b}",
                       "kind": "contrast", "group_a": group_a, "group_b": group_b}],
        "inference": {"method": f"{test} on each edge",
                      "correction": {"p_kind": "fdr", "method": "BH", "alpha": alpha,
                                     "family": f"the {n_edges} edges (N(N-1)/2 of {len(roi_names)} ROIs)",
                                     "statement": f"Benjamini-Hochberg FDR q < {alpha:g} over the "
                                                  f"{n_edges} edges"}},
        "effect": {"measure": "dz" if paired else "d", "ci_level": ci_level, "scope": "each edge",
                   "definition": _edge_columns(paired=paired, units=units, alpha=alpha, n_edges=n_edges,
                                               ci_level=ci_level)["effect_size"]["Description"]},
        "tables": [{"path": "edges.csv", "role": "elements", "headline": True, "n_rows": n_edges,
                    "rows": "one edge of the contrast, significant or not",
                    "description": "every edge's t, both p values, group means, d with its CI and the MDE"}],
        **({"caveats": list(caveats)} if caveats else {}),
        **({"run": {"id": run} if isinstance(run, str) else dict(run)} if run else {}),
    }
    return _write(output_dir, analysis, {"edges.csv": _edge_columns(
        paired=paired, units=units, alpha=alpha, n_edges=n_edges, ci_level=ci_level)},
        n=analysis["design"]["n"], groups=analysis["design"].get("groups"), inputs=inputs,
        settings={"test": test, "alpha": alpha, **dict(settings or {})}, started=started, strict=strict)


# --------------------------------------------------------------------------------- NBS ---
def nbs_tables(results: Mapping[str, Any], roi_names: Sequence[str], *, group_a: str, group_b: str,
               measure: str = FC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The components (one row each) and every edge of every component with its signed t."""
    t = np.asarray(results["t_matrix"], float)
    threshold = float(results["threshold"])
    alpha = float(results.get("alpha", 0.05))
    cid = contrast_id(group_a, group_b)
    comps, edges = [], []
    for k, (nodes, size, p) in enumerate(zip(results["components"], results["component_sizes"],
                                             results["component_pvalues"]), start=1):
        nodes = sorted(int(x) for x in nodes)
        ts = []
        for a_i, a in enumerate(nodes):
            for b in nodes[a_i + 1:]:
                if abs(t[a, b]) > threshold:
                    ts.append(t[a, b])
                    edges.append({"contrast": cid, "measure": measure, "component": k,
                                  "element": f"{roi_names[a]} -- {roi_names[b]}", "stat": t[a, b]})
        signs = {"positive": sum(x > 0 for x in ts), "negative": sum(x < 0 for x in ts)}
        comps.append({"contrast": cid, "contrast_label": f"{group_a} > {group_b}", "measure": measure,
                      "element": str(k), "group_a": group_a, "group_b": group_b,
                      "n_edges": int(size), "stat": int(size), "n_nodes": len(nodes),
                      "n_edges_positive": signs["positive"], "n_edges_negative": signs["negative"],
                      "nodes": "; ".join(roi_names[x] for x in nodes),
                      "p_value": float(p), "significant": float(p) < alpha,
                      "mde_note": results.get("mde_note") or "not computed: network-based statistic component"})
    columns = ["contrast", "contrast_label", "measure", "element", "group_a", "group_b", "n_edges", "stat",
               "n_nodes", "n_edges_positive", "n_edges_negative", "nodes", "p_value", "significant", "mde_note"]
    return (pd.DataFrame(comps, columns=columns),
            pd.DataFrame(edges, columns=["contrast", "measure", "component", "element", "stat"]))


def _nbs_columns(*, threshold: float, alpha: float, n_permutations: int) -> dict:
    return {
        "components.csv": {
            "contrast": {"Description": "the two-group contrast tested", "Standard": "contrast"},
            "contrast_label": {"Description": "the contrast in words", "Standard": "contrast_label"},
            "measure": {"Description": "the connectivity measure", "Standard": "measure"},
            "element": {"Description": "the component's number", "Standard": "element",
                        "ElementName": "component"},
            "group_a": {"Description": "the group higher where an edge's t is positive", "Standard": "group_a"},
            "group_b": {"Description": "the other group", "Standard": "group_b"},
            "n_edges": {"Description": f"the component's edges with |t| > {threshold:g}", "Standard": "n_edges"},
            "stat": {"Description": "the component's size in edges, the NBS test statistic",
                     "Standard": "stat", "StatName": "component_size"},
            "n_nodes": {"Description": "the ROIs the component connects"},
            "n_edges_positive": {"Description": "its edges with t > 0 (group_a higher)"},
            "n_edges_negative": {"Description": "its edges with t < 0 (group_b higher)"},
            "nodes": {"Description": "the ROIs the component connects, by name"},
            "p_value": {"Description": f"the component's FWE p over components: (1 + permutations whose "
                                       f"largest component is at least as large) / (1 + {n_permutations})",
                        "Standard": "p_value", "PKind": "fwe", "PScope": "components, by the permutation "
                                                                         "maximum of component size"},
            "significant": {"Description": f"p_value < {alpha:g}", "Standard": "significant", "Alpha": alpha},
            "mde_note": {"Description": "why there is no minimum detectable effect", "Standard": "mde_note"},
        },
        "component_edges.csv": {
            "contrast": {"Description": "the contrast", "Standard": "contrast"},
            "measure": {"Description": "the connectivity measure", "Standard": "measure"},
            "component": {"Description": "the component the edge belongs to (components.csv element)"},
            "element": {"Description": "the edge, \"A -- B\"", "Standard": "element", "ElementName": "edge"},
            "stat": {"Description": "the edge's signed t (positive: group_a higher)", "Standard": "stat",
                     "StatName": "t", "StatScope": "element"},
        },
    }


def write_nbs_results(
    output_dir: Path,
    results: Mapping[str, Any],
    roi_names: Sequence[str],
    *,
    group_a: str,
    group_b: str,
    n_a: int,
    n_b: int,
    atlas: str,
    name: str,
    title: str | None = None,
    description: str | None = None,
    measure: str = FC,
    modality: str = "func",
    inputs: Sequence[Mapping[str, Any]] = (),
    settings: Mapping[str, Any] | None = None,
    caveats: Sequence[str] = (),
    started: str | None = None,
    run: Mapping[str, Any] | str | None = None,
    strict: bool = False,
):
    """``compute_network_based_statistic``'s results as an analysis folder: ``components.csv``
    (elements, one row per component) and ``component_edges.csv`` (other)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comps, edges = nbs_tables(results, roi_names, group_a=group_a, group_b=group_b, measure=measure)
    comps.to_csv(output_dir / "components.csv", index=False)
    edges.to_csv(output_dir / "component_edges.csv", index=False)
    threshold = float(results["threshold"])
    alpha = float(results.get("alpha", 0.05))
    n_perm = int(results["n_permutations"])
    seed = results.get("seed")
    caveats = [f"Edges enter a component where |t| > {threshold:g}, in either direction, so one "
               "component may hold edges where either group is higher (n_edges_positive, "
               "n_edges_negative); component_edges.csv gives each edge's sign.",
               *(["The permutations were not seeded: a re-run gives slightly different p values."]
                 if seed is None else []),
               *caveats]
    analysis = {
        "id": _analysis_id(modality, "nbs", name),
        "title": title or f"NBS {measure}: {group_a} vs {group_b}",
        "description": description or f"Is there a connected network of edges whose {measure} differs "
                                      f"between {group_a} and {group_b}, over the {atlas} parcellation?",
        "analysis_type": "nbs", "modality": modality, "domain": "connectivity",
        "atlas": {"name": atlas}, "measures": [measure], "role": "exploratory",
        "design": {"n": n_a + n_b, "groups": {group_a: n_a, group_b: n_b}, "test_kinds": ["two_group"]},
        "contrasts": [{"id": contrast_id(group_a, group_b), "label": f"{group_a} > {group_b}",
                       "kind": "contrast", "group_a": group_a, "group_b": group_b}],
        "inference": {"method": f"network-based statistic (Zalesky et al. 2010): Student t on each edge, "
                                f"|t| > {threshold:g}, component size in edges, {n_perm} label permutations",
                      "n_permutations": n_perm,
                      "correction": {"p_kind": "fwe", "method": "nbs", "alpha": alpha,
                                     "family": "the components, by the permutation maximum of component size",
                                     "statement": f"NBS, FWE p < {alpha:g} over components by {n_perm} "
                                                  f"permutations, primary threshold |t| > {threshold:g}"}},
        "effect": {"measure": None, "reason": "a component's size in edges is its statistic; the NBS gives "
                                              "no effect size for a component (edges' t in component_edges.csv)"},
        "tables": [{"path": "components.csv", "role": "elements", "headline": True, "n_rows": len(comps),
                    "rows": "one connected component of supra-threshold edges, significant or not",
                    "description": "every component with its size, nodes, signs and FWE p"},
                   {"path": "component_edges.csv", "role": "other", "n_rows": len(edges),
                    "rows": "one edge of one component",
                    "description": "every edge of every component, with its signed t"}],
        "caveats": caveats,
        **({"run": {"id": run} if isinstance(run, str) else dict(run)} if run else {}),
    }
    return _write(output_dir, analysis, _nbs_columns(threshold=threshold, alpha=alpha, n_permutations=n_perm),
                  n=n_a + n_b, groups={group_a: n_a, group_b: n_b}, inputs=inputs,
                  settings={"threshold": threshold, "n_permutations": n_perm, "seed": seed,
                            **dict(settings or {})}, started=started, strict=strict)


# ------------------------------------------------------------------------ graph metrics ---
#: neurovrai's graph metric names -> the measure vocabulary's (where it has one)
GRAPH_MEASURES = {"degree": "degree", "clustering_coefficient": "clustering",
                  "betweenness_centrality": "betweenness", "global_efficiency": "global_efficiency"}


def write_graph_descriptives(
    atlas_dir: Path,
    *,
    atlas: str,
    name: str,
    n_subjects: int,
    title: str | None = None,
    description: str | None = None,
    modality: str = "func",
    threshold: float | None = None,
    strict: bool = False,
):
    """``batch_graph_metrics``' group summaries as an analysis folder (``descriptives``).

    Reads ``group_node_metrics.csv`` (one row per ROI: each metric's mean and SD) and
    ``group_global_metrics.json``, which it writes as ``group_global_metrics.csv`` (one row per
    metric). No group is tested.
    """
    import json

    atlas_dir = Path(atlas_dir)
    nodes = pd.read_csv(atlas_dir / "group_node_metrics.csv")
    g = json.loads((atlas_dir / "group_global_metrics.json").read_text())
    metrics = sorted({k[:-5] for k in g if k.endswith("_mean")})
    glob = pd.DataFrame([{"metric": m, "mean": g[f"{m}_mean"], "sd": g.get(f"{m}_std"),
                          "n": int(g.get("n_subjects", n_subjects))} for m in metrics])
    glob.to_csv(atlas_dir / "group_global_metrics.csv", index=False)
    node_cols = {"roi": {"Description": "the ROI", "Standard": "element", "ElementName": "ROI"}}
    for c in nodes.columns:
        if c == "roi":
            continue
        base, _, stat = c.rpartition("_")
        node_cols[c] = {"Description": f"{'mean' if stat == 'mean' else 'SD'} over subjects of the ROI's "
                                       f"{base.replace('_', ' ')}"}
    columns = {"group_node_metrics.csv": node_cols, "group_global_metrics.csv": {
        "metric": {"Description": "the global graph metric (batch_graph_metrics' name)"},
        "mean": {"Description": "mean over subjects", "Standard": "mean"},
        "sd": {"Description": "SD over subjects"},
        "n": {"Description": "subjects", "Standard": "n"}}}
    measures = [GRAPH_MEASURES[m] for m in GRAPH_MEASURES
                if any(c.startswith(m + "_") for c in nodes.columns) or m in metrics]
    analysis = {
        "id": _analysis_id(modality, "graph", name),
        "title": title or f"Graph metrics over the {atlas} parcellation",
        "description": description or "Graph-theoretic metrics of each subject's network, summarised "
                                      "over subjects; no group is tested.",
        "analysis_type": "graph", "modality": modality, "domain": "connectivity",
        "atlas": {"name": atlas}, "measures": measures, "role": "descriptive",
        "design": {"n": int(g.get("n_subjects", n_subjects))},
        "inference": {"method": "none: descriptive",
                      "correction": {"p_kind": "none", "family": "no tests",
                                     "statement": "no test was run"}},
        "effect": {"measure": None, "reason": "descriptive; no group test"},
        "tables": [{"path": "group_node_metrics.csv", "role": "descriptives", "headline": True,
                    "n_rows": len(nodes), "rows": "one ROI: each node metric's mean and SD over subjects",
                    "description": "node metrics averaged over subjects"},
                   {"path": "group_global_metrics.csv", "role": "descriptives", "n_rows": len(glob),
                    "rows": "one global metric: its mean and SD over subjects",
                    "description": "global metrics averaged over subjects"}],
        **({"caveats": [f"Networks were thresholded at {threshold:g} before the metrics."]}
           if threshold is not None else {}),
    }
    return _write(atlas_dir, analysis, columns, n=analysis["design"]["n"], groups=None, inputs=(),
                  settings={**({"threshold": threshold} if threshold is not None else {})},
                  started=None, strict=strict)


# ---------------------------------------------------------------------------- shared ---
def _analysis_id(modality: str, analysis_type: str, name: str) -> str:
    from neurovrai.analysis.stats.readout_results import analysis_id
    return analysis_id(modality, analysis_type, name)


def _write(output_dir: Path, analysis: dict, columns: Mapping[str, Mapping[str, dict]], *, n: int,
           groups: Mapping[str, int] | None, inputs: Sequence[Mapping[str, Any]],
           settings: Mapping[str, Any], started: str | None, strict: bool):
    """Column dictionaries, analysis.json and provenance.json, when Lumière is installed."""
    from neurovrai.analysis.stats.readout_results import INSTALL_HINT, lumiere_available, now

    if not lumiere_available():
        logger.warning("Wrote %s; not their column dictionaries, analysis.json or provenance.json: %s",
                       ", ".join(columns), INSTALL_HINT)
        return None
    from lumiere import provenance, write_analysis, write_columns

    from neurovrai.analysis.results import package_entry

    for table, cols in columns.items():
        write_columns(output_dir / table, cols)
    prov = provenance([package_entry()], status="completed", start=started or now(), end=now(),
                      inputs=[dict(i) for i in inputs],
                      subjects={"n": int(n), **({"groups": dict(groups)} if groups else {})},
                      settings=dict(settings))
    report = write_analysis(output_dir, analysis, prov, strict=strict)
    for e in report.errors:
        logger.error(f"results spec: {e}")
    for w in report.warnings:
        logger.warning(f"results spec: {w}")
    return report
