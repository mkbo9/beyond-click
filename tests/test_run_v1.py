"""Checks of the run v1 parts: run folders, SmolVLM2 answer cache (fake answers), measured features,
report-only accuracy, every model with its own shuffled check, checker without SmolVLM2 elements.

Runs the fake chain in a temporary folder, so the .fake_run/ folder is not changed. Run: uv run pytest
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # works even if the package is not installed
from beyond_click import (checker, config, labeller, m1_collect, m2_label, m3_group, m4_describe,  # noqa: E402
                          m5_compare, m6_predict, measured)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = config.load(fake=True)
    base = tmp_path_factory.mktemp("fake_v1")
    c.update(base=base, thumbs=base / "data/raw", interim=base / "data/interim", processed=base / "data/processed",
             models=base / "models", out=base / "outputs", logs=base / "logs", root=base, model_shuffles=10)
    for key in ("thumbs", "interim", "processed", "models", "out", "logs"):
        c[key].mkdir(parents=True, exist_ok=True)
    for step in (m1_collect, m2_label, m3_group, m4_describe):
        step.run(c)
    return c


def test_run_id_gives_own_folders(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    text = (Path(__file__).parents[1] / "config.yaml").read_text()
    cfg_file.write_text(re.sub(r"(?m)^run_id: \S+", "run_id: v9-test", text))
    c = config.load(cfg_file, fake=True)
    assert c["out"].name == "run-v9-test" and c["processed"].name == "run-v9-test" and c["interim"].name == "run-v9-test"
    assert c["thumbs"].name == "raw"                                   # thumbnails are shared
    cfg_file.write_text(re.sub(r"(?m)^run_id: \S+", "run_id: v0", text))
    c0 = config.load(cfg_file, fake=True)
    assert c0["out"].name == "outputs" and c0["processed"].name == "processed"   # v0 = the original folders


def test_answers_are_cached_and_resumed(cfg, capsys):
    cache = cfg["processed"] / labeller.CACHE
    before = pd.read_csv(cache)
    el1 = pd.read_csv(cfg["processed"] / "elements.csv")
    capsys.readouterr()
    m4_describe.element_scores(cfg)                                    # second run: everything from the cache
    assert " 0 to do" in capsys.readouterr().out
    assert len(pd.read_csv(cache)) == len(before)
    pd.testing.assert_frame_equal(pd.read_csv(cfg["processed"] / "elements.csv"), el1)


def test_changed_question_is_asked_again_only_for_that_element(cfg):
    cache = cfg["processed"] / labeller.CACHE
    n0 = len(pd.read_csv(cache))
    c = {**cfg, "questions": {**cfg["questions"], "outdoor": "Is this image taken outside?"}}
    config.set_elements(c)
    m4_describe.element_scores(c)
    added = pd.read_csv(cache).iloc[n0:]
    assert set(added.element) == {"outdoor"} and len(added) == len(pd.read_csv(cfg["interim"] / "labeled.csv"))
    m4_describe.element_scores(cfg)                                    # back to the config wording (from the cache)


def test_stopped_run_continues_where_it_ended(cfg):
    cache = cfg["processed"] / labeller.CACHE
    full = pd.read_csv(cache)
    df = pd.read_csv(cfg["interim"] / "labeled.csv")
    keep = set(df.video_id[:30])                                       # pretend the run stopped after 30 thumbnails
    full[full.video_id.isin(keep)].to_csv(cache, index=False)
    m4_describe.element_scores(cfg)
    again = pd.read_csv(cache, dtype={"qcode": str})
    codes = {labeller.qcode(cfg, q) for q in cfg["questions"].values()}
    current = again[again.qcode.isin(codes)]                           # answers for today's wording
    assert current.groupby("video_id").size().eq(len(cfg["questions"])).all() and current.video_id.nunique() == len(df)
    assert not current.duplicated(["video_id", "element"]).any()        # nothing asked twice


def test_yes_means_probability_above_half(cfg):
    el = pd.read_csv(cfg["processed"] / "elements.csv")
    for e in cfg["questions"]:
        assert (el[f"has_{e}"] == (el[f"p_{e}"] > 0.5)).all()


def test_measured_features_on_simple_images():
    gray = measured.features(Image.new("RGB", (64, 36), (128, 128, 128)))
    assert gray["colourfulness"] == 0 and gray["clutter"] == 0 and gray["contrast"] == 0
    red = Image.new("RGB", (64, 36), (255, 0, 0))
    half = np.zeros((36, 64, 3), np.uint8)
    half[:, 32:] = 255                                                 # one sharp black/white edge
    edge = measured.features(Image.fromarray(half))
    assert measured.features(red)["colourfulness"] > 80 and 0 < edge["clutter"] < 0.1 and edge["contrast"] > 0.4


def test_measured_yes_is_above_the_channel_median():
    raw = pd.DataFrame({"brightness": [1, 2, 3, 4, 10, 20, 30, 40]})
    ch = ["a"] * 4 + ["b"] * 4                                         # channel b is much brighter
    p, has = measured.within_channel(raw, ch)
    assert has.brightness.tolist() == [False, False, True, True] * 2   # judged within each channel
    assert p.brightness.tolist()[:4] == pytest.approx([0, 1 / 3, 2 / 3, 1])


def test_accuracy_is_reported_next_to_the_baseline_and_sets_no_cut(cfg):
    df = pd.read_csv(cfg["interim"] / "labeled.csv")
    sample = df.sample(20, random_state=0)
    pd.DataFrame({"video_id": sample.video_id,
                  "face": np.where(sample.fake_style == "face_text", "yes", "no"),
                  "open_box": "no"}).to_csv(cfg["base"] / "labels.csv", index=False)   # open_box: not a run v1 element
    c = {**cfg, "accuracy_labels": "labels.csv"}
    m4_describe.element_scores(c)
    cuts = json.loads((cfg["processed"] / "element_cuts.json").read_text())
    assert cuts["face"]["n_labeled"] == 20 and cuts["face"]["cut"] == 0.5 and cuts["face"]["status"] == "fixed_0.5"
    assert {"agreement", "baseline", "misses", "false_yes"} <= set(cuts["face"])
    assert "agreement" not in cuts["big_text"] and "open_box" not in cuts
    m4_describe.element_scores(cfg)


def test_every_model_has_its_own_shuffled_check(cfg):
    comp = m5_compare.run(cfg)
    scores = m6_predict.run(cfg)
    assert list(scores.model) == ["fingerprint model", "element-only model", "fingerprint model, raw (not centred)"]
    assert scores.p.between(0, 1).all() and (scores.n_shuffles == 10).all()
    assert (scores.shuffled_low <= scores.shuffled_mean).all() and (scores.shuffled_mean <= scores.shuffled_high).all()
    per_channel = pd.read_csv(cfg["out"] / "predict_channels.csv")
    assert len(per_channel) == 3 * 3                                    # 3 models × 3 channels
    left_out = set(comp[(comp.kind == "element") & comp.verdict.isin(["uninformative", "unreliable"])].name)
    used = scores.set_index("model").loc["element-only model", "features"].split(", ")
    assert left_out and not left_out & set(used)                        # only compared elements in the model


def test_checker_shows_no_smolvlm2_elements(cfg):
    m5_compare.run(cfg)
    m6_predict.run(cfg)
    r = checker.score(cfg["thumbs"] / "c0v001.jpg", cfg, channel="@fake_channel_0")
    assert r["elements"] == {} and "not scored by the checker" in checker.report(r)


def test_answers_of_an_older_method_are_asked_again(cfg, monkeypatch):
    q = cfg["questions"]["face"]
    old = labeller.qcode(cfg, q)
    monkeypatch.setattr(labeller, "METHOD", "older-method")
    assert labeller.qcode(cfg, q) != old                          # new method → new code → not taken from the cache


def test_group_names_come_from_one_sentence_per_thumbnail(cfg):
    class Stub:                                                   # stands in for SmolVLM2 (no model needed)
        def name_group(self, images, c):
            return "stub name", [f"thumbnail {i}" for i in range(len(images))]
    groups = pd.read_csv(cfg["processed"] / "groups.csv")
    df = pd.read_csv(cfg["interim"] / "labeled.csv")
    names = m4_describe._vlm_names(groups, df, cfg, Stub())
    assert set(names.values()) == {"stub name"}
    d = pd.read_csv(cfg["processed"] / "group_descriptions.csv")
    assert d.groupby("group").size().le(cfg["images_per_group"]).all() and set(d.group) == set(names)
    from beyond_click.m7_show import check_pages
    check_pages(cfg)
    assert "what SmolVLM2 saw" in (cfg["out"] / "check_groups.html").read_text()
