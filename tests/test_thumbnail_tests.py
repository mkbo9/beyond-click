"""Checks of the tests on real thumbnails (facts, middle-thumbnail test, occlusion, cards): they reuse the M6 fold
models exactly, never change a run file and keep the public folder free of handles and video ids. Runs the fake
chain in a temporary folder."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # works even if the package is not installed
from beyond_click import (config, m1_collect, m2_label, m3_group, m4_describe, m5_compare,  # noqa: E402
                          m6_predict, m7_explain, reports)

RUN_FILES = ["outputs/compare.csv", "outputs/predict_scores.csv", "data/processed/predictions.csv",
             "data/processed/fingerprints.npz", "data/interim/labeled.csv"]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = config.load(fake=True)
    base = tmp_path_factory.mktemp("fake_tests")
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
    return c


def run_part(cfg, part):
    """Run one part and check that no run file changed."""
    before = {f: (cfg["base"] / f).read_bytes() for f in RUN_FILES}
    d = m7_explain.run(cfg, part, first_new=2)
    assert all((cfg["base"] / f).read_bytes() == b for f, b in before.items())
    return d


def test_facts_refit_reproduces_predictions_and_round_trip_passes(cfg):
    d = run_part(cfg, "facts")
    notes = (d / "notes_facts.txt").read_text()
    assert "rounding only if" in notes and "PASSES" in notes
    assert m7_explain.Scorer(cfg).refit_diff <= 0.0005        # predictions.csv is rounded to 3 decimals
    assert not any((d / "public").iterdir())                  # facts are local only


def test_visible_rows_of_a_320x180_thumbnail():
    lo, hi = m7_explain.visible_rows(320, 180)
    assert round(lo) == 49 and round(hi) == 175               # 126 picture rows, black bars above and below


def test_middle_test_uses_only_middle_thumbnails_and_is_public_safe(cfg):
    d = run_part(cfg, "middle")
    t = pd.read_csv(d / "public" / "middle_test.csv")
    s = t[t.row == "summary"].set_index("view")
    n_mid = int((pd.read_csv(cfg["interim"] / "labeled.csv").label == "middle").sum())
    assert s.loc["all channels", "thumbnails"] == n_mid
    assert s.loc["all channels", "n_shuffles"] == 1000
    assert s.loc["all channels", "ci_low"] <= s.loc["all channels", "mean_rho"] <= s.loc["all channels", "ci_high"]
    ch = t[t.row == "channel"]
    assert ch.alias.str.match(r"ch\d\d$").all() and ch.rho.between(-1, 1).all()
    assert abs(ch.rho.mean() - s.loc["all channels", "mean_rho"]) < 1e-3
    assert "video_id" not in t.columns and "channel_handle" not in t.columns


def test_spearman_from_ranks_matches_scipy():
    import numpy as np
    from scipy import stats
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=40), rng.normal(size=40)
    r = m7_explain.spearman_rows(stats.rankdata(a), stats.rankdata(b))
    assert abs(r - stats.spearmanr(a, b).statistic) < 1e-12


def test_publish_copies_chosen_files_and_never_overwrites(cfg):
    src = run_part(cfg, "middle").name
    mapping = {"middle_test.csv": "tables/middle_test.csv", "middle_test.png": "figures/middle_test.png"}
    dest = m7_explain.publish(cfg, [src], mapping)
    assert (dest / "tables" / "middle_test.csv").exists() and (dest / "figures" / "middle_test.png").exists()
    with pytest.raises(SystemExit):                               # a second copy would overwrite: stops
        m7_explain.publish(cfg, [src], mapping)
    assert "middle_test.csv" not in m7_explain.PUBLISH_TESTS      # the middle test stays local


def test_grey_sets_exactly_one_32px_cell_to_the_mean_colour():
    import numpy as np
    x = np.ones((2, 3, 224, 224))
    m7_explain.Encoder.grey(x, 1, [m7_explain.GRID + 2])           # row 1, column 2
    assert (x[0] == 1).all()
    assert (x[1, :, 32:64, 64:96] == 0).all() and (x[1] == 0).sum() == 3 * 32 * 32


def test_occlusion_sets_follow_the_confident_definitions(cfg):
    d, _ = m7_explain.slice_table(cfg)
    sets = m7_explain.occlusion_sets(cfg, d, group=0, n=150)
    r = d.set_index("video_id")
    assert (r.loc[sets["confident-right top"], "rank"] > 0.8).all()
    assert (r.loc[sets["confident-wrong top"], "rank"] <= 0.2).all()
    assert (r.loc[sets["confident-right bottom"], "label"] == "bottom").all()
    assert r.loc[sets["confident-wrong top"]].confident_error.all()
    assert r.loc[sets["confident-wrong bottom"]].confident_error.all()
    assert (r.loc[sets["g0"], "group"] == 0).all()


def test_picture_squares_cover_the_picture_only():
    sq = m7_explain.picture_squares()
    assert len(sq) == m7_explain.COLS * m7_explain.ROWS
    assert min(t for t, b, l, r in sq) == 49 and max(b for t, b, l, r in sq) == 175   # never the black bars
    assert sum((b - t) * (r - l) for t, b, l, r in sq) == 126 * 224                   # no gaps, no overlaps


def test_occlusion_finds_a_box_that_the_score_depends_on():
    """Machinery check: a scorer that only reads one known box must get its top square on that box."""
    import numpy as np
    sq = m7_explain.picture_squares()
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(20):
        t, l = int(rng.integers(49, 175 - 32 + 1)), int(rng.integers(0, 224 - 32 + 1))
        x = rng.normal(size=(1, 3, 224, 224))
        x[0, :, t:t + 32, l:l + 32] += 3                                                # the box the score reads
        score = lambda F, t=t, l=l: F.reshape(len(F), 3, 224, 224)[:, :, t:t + 32, l:l + 32].sum((1, 2, 3))
        ev = m7_explain.square_map(lambda a: a, lambda a, n: np.repeat(a, n, 0), x, sq, score)
        hits += m7_explain.overlaps(sq, t, l, 32)[np.argmax(ev)]
        assert ev[~m7_explain.overlaps(sq, t, l, 32)].max() == 0                         # other squares: no change
    assert hits == 20


def test_planted_and_occlusion_run_and_stay_local_without_a_passed_planted_test(cfg):
    p = run_part(cfg, "planted")
    s = pd.read_csv(p / "public" / "planted_summary.csv")
    assert 0 <= s.chance_top1.iloc[0] < 0.25 and s.pasted_test.iloc[0] > 0
    assert s.hint_level.iloc[0] == 0.55 and s.reliable_level.iloc[0] == 0.70 and s.grid.iloc[0] == "9 x 5"
    assert s.top1_low95.iloc[0] <= s.top1_on_square.iloc[0] <= s.top1_high95.iloc[0]
    d = m7_explain.run(cfg, "occlusion", first_new=2, occ_group=0)
    notes = (d / "notes_occlusion.txt").read_text()
    if "planted test (newest run): passed" not in notes:
        assert not any((d / "public").iterdir())                                       # not validated: local only
    steps = pd.read_csv(next(d.rglob("occlusion_deletion_steps.csv")))
    assert sorted(steps[steps.set == "all occluded thumbnails"].k) == [1, 2, 3, 4, 5]  # each k its own row
    assert (d / "occlusion_overlays_local.png").exists()


def test_grid_option_sets_the_square_size():
    old = (m7_explain.COLS, m7_explain.ROWS)
    try:
        m7_explain.set_grid("14x8")
        assert len(m7_explain.picture_squares()) == 112
        m7_explain.set_grid("9x5")
        assert len(m7_explain.picture_squares()) == 45
    finally:
        m7_explain.COLS, m7_explain.ROWS = old


def test_wilson_range():
    lo, hi = m7_explain.wilson(40, 98)
    assert 0.31 < lo < 0.32 and 0.50 < hi < 0.51


def test_occlusion_figures_redraw_from_saved_tables_only(cfg):
    pl = run_part(cfg, "planted")
    before = {f: (cfg["base"] / f).read_bytes() for f in RUN_FILES}
    d = m7_explain.run(cfg, "occlusion-figures", first_new=2, sources=[pl.name])
    assert all((cfg["base"] / f).read_bytes() == b for f, b in before.items())
    assert (d / "public" / "occlusion_planted.png").exists()


def test_synthetic_example_is_public_and_uses_no_real_thumbnail(cfg):
    before = {f: (cfg["base"] / f).read_bytes() for f in RUN_FILES}
    d = m7_explain.run(cfg, "synthetic", first_new=2)
    assert all((cfg["base"] / f).read_bytes() == b for f, b in before.items())
    t = pd.read_csv(d / "public" / "synthetic_example.csv")
    assert len(t) == 2 and t.score_0_100.between(0, 100).all()
    assert (d / "public" / "synthetic_example.png").exists()
