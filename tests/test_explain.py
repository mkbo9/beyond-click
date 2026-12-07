"""Checks of the visuals / explanations: they never change a run file, never overwrite their own files, keep the
public folder free of handles and video ids, and reproduce the run's own numbers. Runs the fake chain in a
temporary folder."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # works even if the package is not installed
from beyond_click import (config, m1_collect, m2_label, m3_group, m4_describe, m5_compare,  # noqa: E402
                          m6_predict, m7_explain, reports)
from beyond_click.store import centre_by_channel, load_fingerprints, load_labeled  # noqa: E402

PHRASES = ["two products side by side", "a person outdoors", "big bold text", "a laptop", "a phone in a hand",
           "a smiling face", "a price tag", "a dark background", "a screenshot of an app", "many gadgets on a table",
           "a question mark", "an arrow", "a car", "a kitchen", "a game console", "headphones", "a watch",
           "a chart", "a box", "a red circle", "a city street", "a tablet"]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = config.load(fake=True)
    base = tmp_path_factory.mktemp("fake_explain")
    c.update(base=base, thumbs=base / "data/raw", interim=base / "data/interim", processed=base / "data/processed",
             models=base / "models", out=base / "outputs", logs=base / "logs", root=base,
             model_shuffles=5, permutation_n=200)
    for key in ("thumbs", "interim", "processed", "models", "out", "logs"):
        c[key].mkdir(parents=True, exist_ok=True)
    for step in (m1_collect, m2_label, m3_group, m4_describe, m5_compare, m6_predict):
        step.run(c)
    reports.element_model(c)
    reports.new_only(c, first_new=2)
    reports.slices(c, first_new=2)
    (base / "frozen").mkdir()
    (base / "frozen" / "compare.csv").write_bytes((c["out"] / "compare.csv").read_bytes())
    pd.DataFrame(dict(category="x", phrase=PHRASES)).to_csv(base / "phrases.csv", index=False)
    return c


@pytest.fixture(scope="module")
def run_dir(cfg):
    files = ["compare.csv", "predict_scores.csv", "slices/slices.csv", "new-only/compare.csv"]
    before = {f: (cfg["out"] / f).read_bytes() for f in files}
    pred = (cfg["processed"] / "predictions.csv").read_bytes()
    d = m7_explain.run(cfg, "all", first_new=2, frozen=cfg["base"] / "frozen/compare.csv", archive=None,
                       phrases=cfg["base"] / "phrases.csv", knn_shuffles=20, concept_shuffles=5)
    assert all((cfg["out"] / f).read_bytes() == b for f, b in before.items())     # run files untouched
    assert (cfg["processed"] / "predictions.csv").read_bytes() == pred
    return d


def test_writes_the_expected_files_into_a_new_folder(cfg, run_dir):
    assert run_dir == cfg["out"] / "viz" / "a1"
    pub = {p.name for p in (run_dir / "public").iterdir()}
    for name in ("v1_funnel.png", "v2_models.png", "v6_top_vs_bottom.png", "v3_slices.png", "v5_channel_spread.png",
                 "v7_map_cells.png", "v10_knn.png", "v8_concepts.png", "v6_compare_both_rules.csv", "targets.csv",
                 "v10_knn_summary.csv", "v8_concepts.csv", "v4_reliability.png"):
        assert name in pub
    for local in ("v7_map_points.png", "v7_map_points.csv", "v10_knn_scores.csv",       # per video: never public
                  "prediction_demo.html"):
        assert (run_dir / local).exists() and local not in pub


def test_never_overwrites(cfg, run_dir):
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        m7_explain.run(cfg, "phase1", first_new=2, frozen=None, archive=None, phrases=None, into="a1")
    d2 = m7_explain.run(cfg, "phase1", first_new=2, frozen=None, archive=None, phrases=None)
    m7_explain.run(cfg, "phase2", first_new=2, phrases=None, into="a2", knn_shuffles=5)   # second part, same folder
    assert {"notes_phase1.txt", "notes_phase2.txt"} <= {p.name for p in d2.iterdir()}
    assert d2.name == "a2"                                                   # a fresh folder instead


def test_public_files_have_no_handles_or_ids(cfg, run_dir):
    df = load_labeled(cfg)
    text = " ".join(p.read_text() for p in (run_dir / "public").glob("*.csv")).lower()
    assert not any(h.lower() in text for h in df.channel_handle.unique())
    assert not any(v.lower() in text for v in df.video_id)


def test_slice_auc_matches_reports(cfg, run_dir):
    mine = pd.read_csv(run_dir / "public" / "v3_slices_ci.csv")
    ref = pd.read_csv(cfg["out"] / "slices" / "slices.csv")
    m = mine.merge(ref, on=["name", "slice"]).dropna(subset=["auc", "auc_channels"])
    assert len(m) and np.allclose(m.auc.round(4), m.auc_channels, atol=1e-4)


def test_fold_models_reproduce_m6_predictions(cfg):
    df = load_labeled(cfg)
    Xc = centre_by_channel(load_fingerprints(cfg, df.video_id), df.channel_handle)
    keep = df.label.isin(["top", "bottom"]).to_numpy()
    sub = df[keep]
    pred = pd.read_csv(cfg["processed"] / "predictions.csv").set_index("video_id").p_top.loc[sub.video_id]
    v, diff = m7_explain.fold_direction(Xc[keep], (sub.label == "top").astype(int).to_numpy(),
                                        sub.channel_handle.to_numpy(), check_p=pred.to_numpy())
    assert diff <= 0.0006 and abs(np.linalg.norm(v) - 1) < 1e-9


def test_neighbours_come_from_other_channels():
    rng = np.random.default_rng(0)
    Z = m7_explain.unit(rng.normal(size=(60, 8)))
    ch = np.repeat(np.array(["a", "b", "c"]), 20)
    nb = m7_explain.neighbours(Z, ch, 10, other_channels=True, chunk=7)
    assert not (ch[nb] == ch[:, None]).any()
    nb_all = m7_explain.neighbours(Z, ch, 5, other_channels=False)
    assert not (nb_all == np.arange(60)[:, None]).any()                   # never itself


def test_confirmed_needs_a_finding_and_the_new_channels():
    def comp(rows):
        return pd.DataFrame(rows, columns=["kind", "name", "n_thumbnails", "effect", "ci_low", "ci_high", "q", "verdict"])
    fixed = comp([("element", "a", 50, 0.08, 0.04, 0.12, 0.01, "more in top"),
                  ("element", "b", 50, 0.05, 0.01, 0.09, 0.05, "more in top"),
                  ("group", "g3: x", 50, -0.04, -0.07, -0.01, 0.05, "more in bottom")])
    new = comp([("element", "a", 30, 0.08, 0.02, 0.14, 0.2, "unclear"),
                ("element", "b", 30, 0.04, -0.01, 0.09, 0.3, "unclear"),
                ("group", "g3: other name", 30, -0.05, -0.08, -0.02, 0.2, "unclear")])
    frozen = comp([("element", "a", 50, 0.08, 0.04, 0.12, 0.01, "more in top"),
                   ("element", "b", 50, 0.05, 0.01, 0.09, 0.2, "unclear"),
                   ("group", "g3: auto", 50, -0.04, -0.07, -0.01, 0.0, "uninformative")])
    for c in (fixed, new, frozen):
        c["key"] = [m7_explain.row_key(k, n) for k, n in zip(c.kind, c.name)]
    t = m7_explain.verdicts(fixed, new, frozen).set_index("key")
    assert t.confirmed_fixed.to_dict() == {"a": True, "b": False, "g3": True}
    assert t.confirmed_frozen.to_dict() == {"a": True, "b": False, "g3": False}


def test_publish_copies_plain_names_and_never_overwrites(cfg, run_dir):
    dest = m7_explain.run(cfg, "publish", sources=[run_dir.name])
    assert dest == cfg["base"] / "results" / "run-v1"                     # fake run: inside the fake folder
    assert (dest / "figures" / "top_vs_bottom.png").exists() and (dest / "tables" / "models.csv").exists()
    assert not list(dest.rglob("v*_*.png"))                               # plain names only
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        m7_explain.run(cfg, "publish", sources=[run_dir.name])
