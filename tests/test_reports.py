"""Checks of the reporting views: the new-only view uses only the new channels and never touches the run's own
files; the slices have the expected rows and sane numbers. Runs the fake chain in a temporary folder."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # works even if the package is not installed
from beyond_click import (config, m1_collect, m2_label, m3_group, m4_describe, m5_compare,  # noqa: E402
                          m6_predict, reports)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = config.load(fake=True)
    base = tmp_path_factory.mktemp("fake_reports")
    c.update(base=base, thumbs=base / "data/raw", interim=base / "data/interim", processed=base / "data/processed",
             models=base / "models", out=base / "outputs", logs=base / "logs", root=base,
             model_shuffles=5, permutation_n=200)
    for key in ("thumbs", "interim", "processed", "models", "out", "logs"):
        c[key].mkdir(parents=True, exist_ok=True)
    for step in (m1_collect, m2_label, m3_group, m4_describe, m5_compare, m6_predict):
        step.run(c)
    return c


def test_element_model_matches_m6_when_the_list_is_the_same(cfg):
    out = reports.element_model(cfg)
    m6 = pd.read_csv(cfg["out"] / "predict_scores.csv").set_index("model").loc["element-only model"]
    assert out.features.iloc[0] == m6.features                       # same compared elements as M6 used
    assert abs(out.auc.iloc[0] - m6.auc) < 1e-3                       # same model, same data → same AUC
    ch = pd.read_csv(cfg["out"] / "element_model_channels.csv")
    assert ch.model.str.contains("current list").all() and ch.auc.between(0, 1).all()


def test_new_only_uses_new_channels_and_leaves_run_files_alone(cfg):
    before = {f: (cfg["out"] / f).read_bytes() for f in ("compare.csv", "predict_scores.csv")}
    pred_before = (cfg["processed"] / "predictions.csv").read_bytes()
    v = reports.new_only(cfg, first_new=2)                       # fake: 3 channels → ch02, ch03
    lab = pd.read_csv(v["interim"] / "labeled.csv")
    num = reports.alias_table(cfg, pd.read_csv(cfg["interim"] / "labeled.csv").channel_handle)
    assert lab.channel_handle.nunique() == 2 and lab.channel_handle.map(num).min() == 2
    assert (v["out"] / "compare.csv").exists()
    assert v["out"].parent == cfg["out"] and v["out"].name == "new-only"
    mv = pd.read_csv(v["out"] / "model_new_channels.csv")
    pc = pd.read_csv(cfg["out"] / "predict_channels.csv")
    fp = pc[(pc.model == "fingerprint model") & pc.channel_handle.isin(set(lab.channel_handle))]
    row = mv.set_index("model").loc["fingerprint model"]
    assert row.channels == len(fp) == 2 and abs(row.auc - fp.auc.mean()) < 1e-3   # only new channels averaged
    assert all((cfg["out"] / f).read_bytes() == b for f, b in before.items())   # run's own outputs unchanged
    assert (cfg["processed"] / "predictions.csv").read_bytes() == pred_before


def test_new_only_needs_two_channels(cfg):
    with pytest.raises(SystemExit):
        reports.new_only(cfg, first_new=3)


def test_slices_rows_and_numbers(cfg):
    sl, eff = reports.slices(cfg, first_new=2)
    els = sl[sl.kind == "element"]
    assert set(els.name) <= set(cfg["elements"]) and set(els.slice) <= {"yes", "no"}
    allrow = sl[sl.kind == "all"].iloc[0]
    for e in cfg["elements"]:                                     # yes + no = all thumbnails
        assert els[els.name == e].n.sum() == allrow.n
    assert sl.confident_error_share.between(0, 1).all()
    assert sl.auc_pooled.dropna().between(0, 1).all()
    assert set(eff.channels_from) == {"old", "new"} and "channel_handle" not in eff   # aliases only
    r = pd.read_csv(cfg["processed"] / "predictions_ranked.csv")
    assert r["rank"].between(0, 1).all() and len(r) == allrow.n
