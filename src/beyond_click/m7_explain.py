"""Showing and explaining a finished run. Read-only on every run file; adds new files only.

Phase I (behaviour, black box):
  V1 dataset funnel · V2 models vs their own shuffled checks, per channel · V6 top vs bottom differences
  (published 5% rule next to the 2% rule, all channels and new channels) · V3 slices with a 95% bar over
  channels · V5 per-channel spread of a few rows.
Phase II (what the fingerprint model learned), on channel-centred fingerprints:
  V7 representation map (raw vs channel-centred) · V10 k-nearest neighbours from other channels only ·
  V8 concept directions (model weights compared with CLIP text embeddings of a fixed phrase list) ·
  targets table: what each technique says about the Phase I targets.

Where files go: outputs/<run>/viz/a<N>/ (a new folder for every call unless --into names one). Files meant
for the public results folder go to its public/ sub-folder: aggregated numbers only, channels as ch01…, no
thumbnails, titles or video ids (checked before the call ends). A file that already exists is never
overwritten: the call stops instead.
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import m6_predict, reports
from .m3_group import map_2d
from .m4_describe import group_labels
from .store import centre_by_channel, load_fingerprints, load_labeled, merge_checked

# colours (colour-blind safe pair + neutral inks); shape or text always carries the meaning as well
BLUE, ORANGE, GREY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#e6e6e6", "#191919", "#666666"
FINDING = ("more in top", "more in bottom")
MIN_PER_CLASS = reports.MIN_PER_CLASS       # a channel counts for a slice AUC with >= 3 top and >= 3 bottom
NEUTRAL_PHRASE = "a video thumbnail"        # reference text for the concept directions (as in the phrase scan)
# channel search before collection (channel level, no views); shown in the dataset funnel of a real run
CHANNEL_FUNNEL = [("names tried", 110), ("real channels", 87), ("pass volume + topic", 31),
                  ("pass niche check", 30), ("new after variety rule", 24)]


# ---------- output folder that never overwrites ---------------------------------------------------------
class Writer:
    def __init__(self, cfg, into: str | None = None):
        viz = cfg["out"] / "viz"
        if into:
            self.dir = viz / into
        else:
            i = 1
            while (viz / f"a{i}").exists():
                i += 1
            self.dir = viz / f"a{i}"
        (self.dir / "public").mkdir(parents=True, exist_ok=True)
        self.written = []

    def path(self, name: str, public: bool) -> Path:
        p = self.dir / ("public" if public else "") / name
        if p.exists():
            raise SystemExit(f"STOPPED: {p} exists; nothing is overwritten. Use a new folder (omit --into).")
        self.written.append(p)
        return p

    def csv(self, df: pd.DataFrame, name: str, public: bool) -> None:
        df.to_csv(self.path(name, public), index=False)

    def png(self, fig, name: str, public: bool) -> None:
        import matplotlib.pyplot as plt
        fig.savefig(self.path(name, public), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def text(self, s: str, name: str, public: bool) -> None:
        self.path(name, public).write_text(s, encoding="utf-8")


def _plt():
    import matplotlib
    matplotlib.use("Agg")                       # files only, no window
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})
    return plt


def mean_ci(a) -> tuple:
    """Mean and 95% t-interval over the values (here: channels)."""
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return np.nan, np.nan, np.nan
    if len(a) == 1:
        return a[0], np.nan, np.nan
    half = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return a.mean(), a.mean() - half, a.mean() + half


def row_key(kind: str, name: str) -> str:
    """Group rows are matched by number (gN), because the display names changed after the frozen run."""
    m = re.match(r"g(\d+)\b", str(name))
    return f"g{m.group(1)}" if kind == "group" and m else str(name)


def alias_info(cfg, handles, first_new: int) -> pd.DataFrame:
    num = reports.alias_table(cfg, handles)
    return pd.DataFrame([dict(channel_handle=h, alias=f"ch{n:02d}", new=n >= first_new) for h, n in num.items()])


# ---------- inputs --------------------------------------------------------------------------------------
RUN_FILES = ["compare.csv", "predict_scores.csv", "predict_channels.csv", "element_model.csv",
             "element_model_channels.csv", "new-only/compare.csv", "new-only/model_new_channels.csv",
             "slices/slices.csv", "slices/channel_effects.csv"]
ARCHIVE_NAME = {"new-only/compare.csv": "new-only/compare.csv",
                "new-only/model_new_channels.csv": "new-only/model_new_channels.csv",
                "slices/slices.csv": "slices/slices.csv", "slices/channel_effects.csv": "slices/channel_effects.csv"}


def check_archive(cfg, archive: Path | None) -> list:
    """Are the run files the same bytes as the archived copies? (report only)"""
    lines = []
    if not archive or not archive.exists():
        return ["archive check skipped (no archive folder)"]
    for f in RUN_FILES:
        a = archive / ARCHIVE_NAME.get(f, f"results/{f}")
        r = cfg["out"] / f
        if not r.exists() or not a.exists():
            lines.append(f"{f}: missing ({'run' if not r.exists() else 'archive'})")
        else:
            lines.append(f"{f}: {'same as archive' if r.read_bytes() == a.read_bytes() else 'DIFFERENT from archive'}")
    return lines


def load_compare(cfg, frozen_path: Path | None):
    fixed = pd.read_csv(cfg["out"] / "compare.csv")
    new = pd.read_csv(cfg["out"] / "new-only" / "compare.csv")
    frozen = pd.read_csv(frozen_path) if frozen_path and Path(frozen_path).exists() else None
    for c in [fixed, new] + ([frozen] if frozen is not None else []):
        c["key"] = [row_key(k, n) for k, n in zip(c.kind, c.name)]
    return fixed, new, frozen


def verdicts(fixed, new, frozen) -> pd.DataFrame:
    """One row per compared row: both rules, all channels and new channels, confirmed or not."""
    t = fixed.set_index("key")[["kind", "name", "n_thumbnails", "effect", "ci_low", "ci_high", "q", "verdict"]]
    n = new.set_index("key")[["effect", "ci_low", "ci_high", "verdict"]].add_prefix("new_")
    t = t.join(n, how="left")
    if frozen is not None:
        f = frozen.set_index("key")[["effect", "ci_low", "ci_high", "q", "verdict"]].add_prefix("frozen_")
        t = t.join(f, how="outer")
        t["kind"] = t.kind.fillna(frozen.set_index("key").kind)
        t["name"] = t.name.fillna(t.index.to_series())
    sign = np.sign(t.effect)
    new_ok = ((t.new_ci_low > 0) & (sign > 0)) | ((t.new_ci_high < 0) & (sign < 0))
    t["confirmed_fixed"] = t.verdict.isin(FINDING) & new_ok
    if frozen is not None:
        t["confirmed_frozen"] = t.frozen_verdict.isin(FINDING) & new_ok
    return t.reset_index()


# ---------- V1 dataset funnel ---------------------------------------------------------------------------
def v1_funnel(cfg, w: Writer, df: pd.DataFrame, n_channels: int) -> list:
    plt = _plt()
    logs = sorted(cfg["logs"].glob("collect_*.csv"))
    skip = pd.DataFrame(columns=["reason", "count"])
    used_log = None
    if logs:
        lg = pd.read_csv(logs[-1])
        lg = lg[lg.channel_handle.isin(set(df.channel_handle))]
        if len(lg):
            used_log = logs[-1].name
            skip = lg.groupby("reason", as_index=False)["count"].sum().sort_values("count", ascending=False)
    lab = df.label.value_counts()
    rows = []
    if cfg["mode"] != "fake":
        rows += [dict(part="channels", stage=s, count=c) for s, c in CHANNEL_FUNNEL]
        rows.append(dict(part="channels", stage=f"in the run (+ {n_channels - 24} earlier channels)", count=n_channels))
    else:
        rows.append(dict(part="channels", stage="in the run", count=n_channels))
    rows += [dict(part="videos skipped", stage=r, count=int(c)) for r, c in zip(skip.reason, skip["count"])]
    rows += [dict(part="thumbnails", stage="kept (long, 6–36 months, ≤ 200 per channel)", count=len(df)),
             dict(part="thumbnails", stage="top 20% of the channel", count=int(lab.get("top", 0))),
             dict(part="thumbnails", stage="middle (not compared)", count=int(lab.get("middle", 0))),
             dict(part="thumbnails", stage="bottom 20% of the channel", count=int(lab.get("bottom", 0)))]
    f = pd.DataFrame(rows)
    w.csv(f, "v1_funnel.csv", public=True)

    parts = [p for p in ("channels", "videos skipped", "thumbnails") if (f.part == p).any()]
    fig, axes = plt.subplots(len(parts), 1, figsize=(8, 1.2 + 0.32 * len(f)),
                             gridspec_kw=dict(height_ratios=[(f.part == p).sum() for p in parts]))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, parts):
        s = f[f.part == p].iloc[::-1]
        colours = [BLUE if st.startswith("top ") else ORANGE if st.startswith("bottom ") else
                   GREY if p == "videos skipped" else INK2 for st in s.stage]
        ax.barh(s.stage, s["count"], color=colours, height=0.6)
        for y, c in enumerate(s["count"]):
            ax.text(c, y, f" {c:,}", va="center", color=INK, fontsize=8)
        ax.set_title(p, loc="left", fontsize=9)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    top, bot = int(lab.get("top", 0)), int(lab.get("bottom", 0))
    fig.suptitle(f"{n_channels} channels, {len(df):,} thumbnails, built by the pipeline; "
                 f"{top:,} top vs {bot:,} bottom compared", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v1_funnel.png", public=True)
    return [f"V1: {n_channels} channels, {len(df)} thumbnails (top {top}, bottom {bot}); skip log: {used_log}"]


# ---------- V2 models vs their own shuffled checks ------------------------------------------------------
def model_rows(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores (one row per model) and per-channel AUCs, with labels that say which element list was used."""
    sc = pd.read_csv(cfg["out"] / "predict_scores.csv")
    ch = pd.read_csv(cfg["out"] / "predict_channels.csv")
    n_el = lambda feats: len(str(feats).split(", "))                                  # noqa: E731
    label = {"fingerprint model": "fingerprint model (channel-centred)",
             "fingerprint model, raw (not centred)": "fingerprint model, raw (not centred)"}
    el = sc[sc.model == "element-only model"]
    if len(el):
        label["element-only model"] = f"element-only, {n_el(el.features.iloc[0])} elements (published 5% rule)"
    sc["rule"] = np.where(sc.model == "element-only model", "published 5%", "independent of the rule")
    if (cfg["out"] / "element_model.csv").exists():
        e2 = pd.read_csv(cfg["out"] / "element_model.csv")
        e2["model"] = "element-only model (current list)"
        e2["rule"] = "2%"
        label["element-only model (current list)"] = f"element-only, {n_el(e2.features.iloc[0])} elements (2% rule)"
        sc = pd.concat([sc, e2], ignore_index=True)
        ch = pd.concat([ch, pd.read_csv(cfg["out"] / "element_model_channels.csv")], ignore_index=True)
    sc["label"] = sc.model.map(label)
    ch["label"] = ch.model.map(label)
    order = ["fingerprint model", "element-only model", "element-only model (current list)",
             "fingerprint model, raw (not centred)"]
    sc["o"] = sc.model.map({m: i for i, m in enumerate(order)})
    return sc.sort_values("o").drop(columns="o"), ch


def v2_models(cfg, w: Writer, al: pd.DataFrame) -> list:
    plt = _plt()
    sc, ch = model_rows(cfg)
    ch = ch.merge(al, on="channel_handle", how="left")
    rng = np.random.default_rng(0)                  # jitter only
    fig, ax = plt.subplots(figsize=(9, 1.1 + 0.9 * len(sc)))
    lines, summary = [], []
    for i, r in enumerate(sc.itertuples()):
        y = len(sc) - 1 - i
        ax.add_patch(plt.Rectangle((r.shuffled_low, y - 0.32), r.shuffled_high - r.shuffled_low, 0.64,
                                   color=LIGHT, zorder=0))
        c = ch[ch.model == r.model]
        for new, face in ((False, "none"), (True, BLUE)):
            s = c[c.new == new]
            ax.scatter(s.auc, y + rng.uniform(-0.25, 0.25, len(s)), s=22, facecolors=face,
                       edgecolors=BLUE if new else GREY, linewidths=1, zorder=2)
        m_all, m_new = c.auc.mean(), c[c.new].auc.mean()
        _, n_lo, n_hi = mean_ci(c[c.new].auc)
        ax.plot([m_all, m_all], [y - 0.38, y + 0.38], color=INK, lw=2.5, zorder=3)
        ax.scatter([m_new], [y + 0.42], marker="v", s=40, color=BLUE, zorder=3)
        k_new, n_new = int((c[c.new].auc > 0.5).sum()), int(c.new.sum())
        ax.text(1.005, y, f"{r.auc:.3f} (shuffled {r.shuffled_mean:.3f}, p = {r.p:.3f})\n"
                          f"new channels {m_new:.3f}, > 0.5 in {k_new}/{n_new}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
        summary.append(dict(model=r.label, rule=r.rule, auc=r.auc, shuffled_mean=r.shuffled_mean,
                            shuffled_low=r.shuffled_low, shuffled_high=r.shuffled_high, p=r.p,
                            n_shuffles=r.n_shuffles, auc_new_channels=round(m_new, 4),
                            new_ci_low=round(n_lo, 4), new_ci_high=round(n_hi, 4),
                            new_channels_above_half=k_new, new_channels=n_new,
                            channels_above_half=int((c.auc > 0.5).sum()), channels=len(c)))
        lines.append(f"V2: {r.label}: {r.auc:.3f} vs shuffled {r.shuffled_mean:.3f}; new {m_new:.3f} ({k_new}/{n_new})")
    ax.axvline(0.5, color=GREY, ls=":", lw=1)
    ax.set_xlim(min(0.35, ch.auc.min() - 0.02), max(0.9, ch.auc.max() + 0.03))
    ax.set_yticks(range(len(sc)))
    ax.set_yticklabels(sc.label.iloc[::-1])
    ax.set_xlabel("AUC per channel (0.5 = coin flip) · each channel scored by a model that never saw it")
    n_new_all, n_old_all = int(al.new.sum()), int((~al.new).sum())
    ax.set_title(f"Dots = channels (filled = {n_new_all} new, open = {n_old_all} earlier) · bar = average · "
                 "▼ = new-channel average · grey = 95% of shuffled averages", loc="left", fontsize=8,
                 fontweight="normal", color=INK2)
    fp = sc.iloc[0]
    fig.suptitle(f"The fingerprint model beats its own shuffled check: {fp.auc:.3f} vs {fp.shuffled_mean:.3f}",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v2_models.png", public=True)
    w.csv(pd.DataFrame(summary).round(4), "v2_model_scores.csv", public=True)
    w.csv(ch[["label", "alias", "new", "auc", "n_top", "n_bottom"]].rename(columns=dict(label="model")),
          "v2_model_channels.csv", public=True)
    return lines


# ---------- V6 top vs bottom ----------------------------------------------------------------------------
def v6_compare(cfg, w: Writer, t: pd.DataFrame, has_frozen: bool, n_new: int) -> list:
    plt = _plt()
    t = t.copy()
    t["sort"] = t.effect.fillna(t.get("frozen_effect", t.effect)).fillna(0)
    t = t.sort_values(["sort"]).reset_index(drop=True)
    panels = ([("frozen_", "Published settings (5% minimum share)", "confirmed_frozen")] if has_frozen else []) + \
             [("", "2% minimum share (lowered after the first results)", "confirmed_fixed")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 2.6, 1.4 + 0.26 * len(t)), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (pre, title, conf) in zip(axes, panels):
        for y, r in t.iterrows():
            v = r.get(pre + "verdict")
            if not isinstance(v, str) or v in ("uninformative", "unreliable"):
                ax.text(0, y, "not tested (too rare or too common)", ha="center", va="center", fontsize=7, color=GREY)
                continue
            e, lo, hi = 100 * r[pre + "effect"], 100 * r[pre + "ci_low"], 100 * r[pre + "ci_high"]
            col = BLUE if v == "more in top" else ORANGE if v == "more in bottom" else GREY
            ax.plot([lo, hi], [y, y], color=col, lw=1.6)
            ax.scatter([e], [y], s=36, color=col if r[conf] else "white", edgecolors=col, linewidths=1.4, zorder=3)
            if not np.isnan(r.new_effect) and r.new_verdict not in ("uninformative", "unreliable"):
                ax.plot([100 * r.new_ci_low, 100 * r.new_ci_high], [y + 0.3, y + 0.3], color=INK2, lw=0.8)
                ax.scatter([100 * r.new_effect], [y + 0.3], marker="d", s=14, color=INK2, zorder=3)
            if v not in FINDING:
                ax.text(hi, y, f" {lo:+.1f} to {hi:+.1f}", va="center", fontsize=6.5, color=INK2)
        ax.axvline(0, color=GREY, lw=1, ls=":")
        ax.set_title(title, loc="left")
        ax.set_xlabel("share among top − share among bottom (points), 95% bar over channels")
    labels = [f"{'✓ ' if (r.confirmed_fixed or r.get('confirmed_frozen', False)) else ''}{r['name']}"
              for _, r in t.iterrows()]
    axes[0].set_yticks(range(len(t)))
    axes[0].set_yticklabels(labels)
    first = "confirmed_frozen" if has_frozen else "confirmed_fixed"
    conf0 = t[t[first]]["name"].tolist()
    conf_fix_only = [n for n in t[t.confirmed_fixed]["name"] if n not in conf0]
    fig.suptitle(f"Appears more often in top (blue) or bottom (orange) thumbnails; filled = confirmed on the {n_new} "
                 "new channels (grey ◆ = new channels alone); ✓ = confirmed", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v6_top_vs_bottom.png", public=True)
    cols = [c for c in ["key", "kind", "name", "n_thumbnails", "frozen_effect", "frozen_ci_low", "frozen_ci_high",
                        "frozen_q", "frozen_verdict", "confirmed_frozen", "effect", "ci_low", "ci_high", "q", "verdict",
                        "confirmed_fixed", "new_effect", "new_ci_low", "new_ci_high", "new_verdict"] if c in t]
    w.csv(t[cols].iloc[::-1], "v6_compare_both_rules.csv", public=True)
    return [f"V6: confirmed under {'published 5%' if has_frozen else 'fixed'} rule: {conf0}",
            f"V6: confirmed only with the 2% rule: {conf_fix_only}"]


# ---------- per-video table for slices, kNN and targets --------------------------------------------------
def slice_table(cfg) -> tuple[pd.DataFrame, list]:
    """predictions + rank + confident error + elements + groups (per video, local only) and the slice masks."""
    d = reports.ranked_predictions(cfg)
    d = merge_checked(d, cfg, "elements.csv", "m4")
    d = merge_checked(d, cfg, "groups.csv", "m3")
    names = group_labels(cfg)
    masks = []
    for e in cfg["elements"]:
        has = d[f"has_{e}"].astype(bool)
        masks += [("element", e, "yes", e, has.to_numpy()), ("element", e, "no", e, (~has).to_numpy())]
    for g, label in names.items():
        masks.append(("group", label, "in group", f"g{g}", (d.group == g).to_numpy()))
    return d, masks


def per_channel(s: pd.DataFrame, score: str) -> tuple[list, list]:
    """Per channel inside a slice: AUC of `score` (>= 3 top and >= 3 bottom) and mean p_top (>= 3 thumbnails)."""
    aucs, means = [], []
    for _, g in s.groupby("channel_handle"):
        top = g.label == "top"
        if top.sum() >= MIN_PER_CLASS and (~top).sum() >= MIN_PER_CLASS:
            aucs.append(roc_auc_score(top, g[score]))
        if len(g) >= MIN_PER_CLASS:
            means.append(g[score].mean())
    return aucs, means


def v3_slices(cfg, w: Writer, d, masks, t: pd.DataFrame) -> list:
    plt = _plt()
    sl = pd.read_csv(cfg["out"] / "slices" / "slices.csv")
    tested = set(t[t.verdict.notna() & ~t.verdict.isin(["uninformative", "unreliable"])].key)
    confirmed = set(t[t.confirmed_fixed | t.get("confirmed_frozen", False)].key)
    rows, worst = [], 0.0
    for kind, name, val, key, m in masks:
        if key not in tested or not m.any():
            continue
        aucs, means = per_channel(d[m], "p_top")
        a, alo, ahi = mean_ci(aucs)
        p, plo, phi = mean_ci(means)
        ref = sl[(sl.name == name) & (sl.slice == val)]
        if len(ref) and not np.isnan(a) and not np.isnan(ref.auc_channels.iloc[0]):
            worst = max(worst, abs(round(a, 4) - ref.auc_channels.iloc[0]))       # same numbers as 09's slices.csv
        rows.append(dict(kind=kind, name=name, slice=val, key=key, n=int(m.sum()),
                         channels_auc=len(aucs), auc=a, auc_low=alo, auc_high=ahi, channels_p=len(means),
                         mean_p_top=p, p_low=plo, p_high=phi,
                         confident_error_share=d.confident_error[m].mean(), confirmed=key in confirmed))
    r = pd.DataFrame(rows)
    allv = per_channel(d, "p_top")
    base_p = np.mean(allv[1])
    show = [e for e in ("comparison", "colourfulness", "face", "big_text") if (r.name == e).any()]
    if len(show) < 4:                               # fake run: the first compared elements
        show += [e for e in r[r.kind == "element"].name.unique() if e not in show][:4 - len(show)]
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.45 * 2 * len(show)))
    labels, ticks, y = [], [], 0
    for e in show[::-1]:
        for val in ("no", "yes"):
            q = r[(r.name == e) & (r.slice == val)]
            if q.empty:
                continue
            q = q.iloc[0]
            c = BLUE if val == "yes" else GREY
            ax.plot([q.p_low, q.p_high], [y, y], color=c, lw=1.5)
            ax.scatter([q.mean_p_top], [y], s=40, color=c if val == "yes" else "white", edgecolors=c, zorder=3)
            ax.text(q.p_high + 0.004, y, f" {q.mean_p_top:.3f}", va="center", fontsize=8, color=INK2)
            labels.append(f"{'✓ ' if q.confirmed else ''}{e}: {val}")
            ticks.append(y)
            y += 1
        y += 0.5                                    # small gap between elements
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.axvline(base_p, color=INK2, ls="--", lw=1)
    ax.set_xlabel("the model's average score (p_top) for these thumbnails, average over channels")
    ax.set_title("blue = element present, open grey = absent · bar = 95% over channels · dashed = all thumbnails",
                 loc="left", fontsize=8, fontweight="normal", color=INK2)
    top = r[(r.name == show[0]) & (r.slice == "yes")]
    no = r[(r.name == show[0]) & (r.slice == "no")]
    head = "What the model rates higher"
    if len(top) and len(no):
        head += (f": {show[0]} thumbnails get {top.mean_p_top.iloc[0]:.2f} on average, "
                 f"without {no.mean_p_top.iloc[0]:.2f}")
    fig.suptitle(head, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v3_slices.png", public=True)
    w.csv(r.round(4), "v3_slices_ci.csv", public=True)
    return [f"V3: {len(r)} slices; largest difference to slices.csv AUC = {worst:.4f} (should be 0)"]


# ---------- V5 per-channel spread -----------------------------------------------------------------------
def v5_spread(cfg, w: Writer, t: pd.DataFrame, want=("comparison", "colourfulness", "face", "g13")) -> list:
    plt = _plt()
    eff = pd.read_csv(cfg["out"] / "slices" / "channel_effects.csv")
    eff["key"] = [row_key(k, n) for k, n in zip(eff.kind, eff.row)]
    keys = [k for k in want if k in set(eff.key)]
    if len(keys) < len(want):                       # fake run: fill with the first other compared rows
        keys += [k for k in t.key if k in set(eff.key) and k not in keys][:len(want) - len(keys)]
    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 1.5 * len(keys) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    lines, out = [], []
    for ax, k in zip(axes, keys):
        e = eff[eff.key == k]
        r = t.set_index("key").loc[k]
        for y, (grp, face) in enumerate((("old", "none"), ("new", BLUE))):
            s = e[e.channels_from == grp]
            ax.scatter(100 * s.effect, np.full(len(s), y) + np.random.default_rng(1).uniform(-0.15, 0.15, len(s)),
                       s=18, facecolors=face, edgecolors=BLUE if grp == "new" else GREY, linewidths=1)
        ax.plot([100 * r.ci_low, 100 * r.ci_high], [2, 2], color=INK, lw=2)
        ax.scatter([100 * r.effect], [2], color=INK, s=30, zorder=3)
        ax.axvline(0, color=GREY, ls=":", lw=1)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([f"earlier ({(e.channels_from == 'old').sum()})", f"new ({(e.channels_from == 'new').sum()})",
                            "average, 95% bar"], fontsize=7.5)
        pos, neg, zero = int((e.effect > 0).sum()), int((e.effect < 0).sum()), int((e.effect == 0).sum())
        ax.set_title(f"{r['name']}: higher among top in {pos} channels, among bottom in {neg}, equal in {zero} "
                     f"(of {len(e)})", loc="left", fontsize=9)
        lines.append(f"V5: {r['name']}: up {pos} · down {neg} · equal {zero}; average {100 * r.effect:+.1f}")
        out.append(e.assign(name=r["name"]))
    axes[-1].set_xlabel("share among top − share among bottom, per channel (points)")
    fig.suptitle("How much channels differ: one dot per channel, average with its 95% bar on top", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v5_channel_spread.png", public=True)
    w.csv(pd.concat(out)[["name", "alias", "channels_from", "effect", "n_top", "n_bottom"]], "v5_channel_spread.csv",
          public=True)
    return lines


# ---------- Phase II helpers ----------------------------------------------------------------------------
def fingerprints(cfg):
    """All thumbnails: raw and channel-centred fingerprints (centring as in M6: all thumbnails, no labels)."""
    df = load_labeled(cfg)
    X = load_fingerprints(cfg, df.video_id)
    Xc = centre_by_channel(X, df.channel_handle)
    return df, X.astype("float64"), Xc


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def neighbours(Z, ch, k, other_channels: bool, chunk=1000) -> np.ndarray:
    """Indices of the k most similar rows (cosine; Z has unit rows); never the row itself; other channels only
    if other_channels."""
    idx = np.empty((len(Z), k), dtype=int)
    for s in range(0, len(Z), chunk):
        S = Z[s:s + chunk] @ Z.T
        S[np.arange(len(S)), np.arange(s, s + len(S))] = -np.inf
        if other_channels:
            S[ch[s:s + chunk, None] == ch[None, :]] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
        idx[s:s + chunk] = np.take_along_axis(part, order, 1)
    return idx


def shuffle_within(y, ch, rng):
    y_s = y.copy()
    for c in np.unique(ch):
        m = ch == c
        y_s[m] = rng.permutation(y_s[m])
    return y_s


# ---------- V7 representation map ----------------------------------------------------------------------
def v7_map(cfg, w: Writer, df, X, Xc, al, k=10) -> list:
    plt = _plt()
    ch = df.channel_handle.to_numpy()
    share = {}
    for name, Z in (("raw", unit(X)), ("channel-centred", unit(Xc))):
        nb = neighbours(Z, ch, k, other_channels=False)
        share[name] = float((ch[nb] == ch[:, None]).mean())
    counts = pd.Series(ch).value_counts()
    chance = float(((counts - 1) / (len(ch) - 1) * counts).sum() / len(ch))
    t0 = time.time()
    xy_raw, xy_c = map_2d(X, cfg["seed"]), map_2d(Xc, cfg["seed"])
    secs = time.time() - t0
    try:
        import umap  # noqa: F401
        method = "UMAP"
    except ImportError:
        method = "PCA (umap not installed)"
    w.csv(pd.DataFrame([dict(space=s, k=k, same_channel_neighbour_share=round(v, 4), chance=round(chance, 4),
                             thumbnails=len(ch)) for s, v in share.items()]), "v7_neighbour_channel_share.csv",
          public=True)
    code = pd.Series(ch).map(al.set_index("channel_handle").alias).to_numpy()
    lab = df.label.to_numpy()
    w.csv(pd.DataFrame(dict(video_id=df.video_id, alias=code, label=lab, raw_x=xy_raw[:, 0], raw_y=xy_raw[:, 1],
                            centred_x=xy_c[:, 0], centred_y=xy_c[:, 1])).round(4), "v7_map_points.csv", public=False)
    head = (f"Raw fingerprints group by channel ({100 * share['raw']:.0f}% of the 10 nearest neighbours from the same "
            f"channel); after centring {100 * share['channel-centred']:.0f}% (chance {100 * chance:.0f}%)")

    # local: one dot per thumbnail
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    cmap = plt.get_cmap("tab20")
    codes = pd.factorize(code)[0]
    axes[0].scatter(xy_raw[:, 0], xy_raw[:, 1], s=2, c=[cmap(i % 20) for i in codes], alpha=0.7, linewidths=0)
    axes[0].set_title("raw: colour = channel", loc="left")
    mid = lab == "middle"
    axes[1].scatter(xy_c[mid, 0], xy_c[mid, 1], s=1.5, color=LIGHT, linewidths=0)
    for l, c in (("bottom", ORANGE), ("top", BLUE)):
        m = lab == l
        axes[1].scatter(xy_c[m, 0], xy_c[m, 1], s=3, color=c, alpha=0.7, linewidths=0, label=l)
    axes[1].legend(markerscale=4, frameon=False)
    axes[1].set_title("channel-centred: top / bottom (middle = light grey)", loc="left")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(head + f" · {method} map", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v7_map_points.png", public=False)

    # public candidate: cells of >= 5 thumbnails only (no single thumbnail visible)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    dom = lambda v: np.bincount(np.asarray(v, dtype=int)).max() / len(v)               # noqa: E731
    h1 = axes[0].hexbin(xy_raw[:, 0], xy_raw[:, 1], C=codes, reduce_C_function=dom, gridsize=20, mincnt=10,
                        cmap="Blues", vmin=0, vmax=1, linewidths=0.2, edgecolors="white")
    fig.colorbar(h1, ax=axes[0], shrink=0.7, label="share of the cell's most common channel")
    axes[0].set_title("raw fingerprints", loc="left")
    tb = lab != "middle"
    h2 = axes[1].hexbin(xy_c[tb, 0], xy_c[tb, 1], C=(lab[tb] == "top").astype(float), reduce_C_function=np.mean,
                        gridsize=14, mincnt=15, cmap="PuOr", vmin=0.25, vmax=0.75, linewidths=0.2, edgecolors="white")
    fig.colorbar(h2, ax=axes[1], shrink=0.7, label="share of top among top/bottom in the cell (0.5 = even)")
    axes[1].set_title("channel-centred fingerprints (top/bottom only)", loc="left")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(head + f" · {method} map; cells with ≥ 10 (left) / ≥ 15 (right) thumbnails", x=0.01, ha="left",
                 fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v7_map_cells.png", public=True)
    notes = map_areas(cfg, w, df, xy_c)
    notes += map_page(cfg, w, df, xy_c)
    return notes + [f"V7: same-channel neighbours raw {share['raw']:.3f} · centred {share['channel-centred']:.3f} · chance "
            f"{chance:.3f} · map {method} {secs:.0f} s"]


def map_areas(cfg, w: Writer, df, xy, k=30, n_shuffles=200) -> list:
    """Descriptive: where on the centred map do top or bottom thumbnails cluster, and what is there?
    Local share = share of top among a top/bottom thumbnail's k nearest top/bottom neighbours on the map.
    top-leaning area: local share >= 0.6 · bottom-leaning: <= 0.4. Shuffled check: the same with labels shuffled
    within channels (how much "area" appears by chance)."""
    from sklearn.neighbors import NearestNeighbors
    keep = df.label.isin(["top", "bottom"]).to_numpy()
    sub = df[keep].reset_index(drop=True)
    y = (sub.label == "top").astype(int).to_numpy()
    ch = sub.channel_handle.to_numpy()
    nb = NearestNeighbors(n_neighbors=k + 1).fit(xy[keep]).kneighbors(xy[keep], return_distance=False)[:, 1:]
    local = y[nb].mean(1)
    lean = lambda v: float(((v >= 0.6) | (v <= 0.4)).mean())                     # noqa: E731
    rng = np.random.default_rng(cfg["seed"])
    sh = np.array([lean(ys[nb].mean(1)) for ys in (shuffle_within(y, ch, rng) for _ in range(n_shuffles))])
    area = np.where(local >= 0.6, "top-leaning", np.where(local <= 0.4, "bottom-leaning", "mixed"))
    el = merge_checked(sub[["video_id"]], cfg, "elements.csv", "m4")
    gr = merge_checked(sub[["video_id"]], cfg, "groups.csv", "m3")
    names = group_labels(cfg)
    rows = []
    for a in ("top-leaning", "bottom-leaning"):
        m = area == a
        if not m.any():
            continue
        rows.append(dict(area=a, kind="size", name="thumbnails", share_in_area=int(m.sum()), share_all=len(m),
                         lift=np.nan))
        for e in cfg["elements"]:
            v = el[f"has_{e}"].astype(bool).to_numpy()
            rows.append(dict(area=a, kind="element", name=e, share_in_area=v[m].mean(), share_all=v.mean(),
                             lift=v[m].mean() / max(v.mean(), 1e-9)))
        for g, label in names.items():
            v = (gr.group == g).to_numpy()
            if v[m].sum() >= 10:
                rows.append(dict(area=a, kind="group", name=label, share_in_area=v[m].mean(), share_all=v.mean(),
                                 lift=v[m].mean() / max(v.mean(), 1e-9)))
    t = pd.DataFrame(rows)
    t = t.assign(o=t.lift.fillna(99)).sort_values(["area", "kind", "o"], ascending=[False, True, False]).drop(columns="o")
    w.csv(t.round(4), "v7_map_areas.csv", public=True)
    real = lean(local)
    top3 = {a: t[(t.area == a) & (t.kind == "group")].head(3).name.tolist() for a in ("top-leaning", "bottom-leaning")}
    return [f"V7 areas: {100 * real:.0f}% of top/bottom thumbnails sit in a leaning area (shuffled "
            f"{100 * sh.mean():.0f}%, 95% {100 * np.quantile(sh, 0.025):.0f}–{100 * np.quantile(sh, 0.975):.0f}%); "
            f"top-leaning groups {top3['top-leaning']}; bottom-leaning groups {top3['bottom-leaning']}"]


def map_page(cfg, w: Writer, df, xy) -> list:
    """Local interactive page of the channel-centred map (hover = thumbnail), with M7's own map code."""
    try:
        import plotly  # noqa: F401
    except ImportError:
        return ["V7 page: plotly not installed, skipped"]
    from . import m7_show
    folder = w.dir / "map_centred"
    if (folder / "map.html").exists():
        raise SystemExit(f"STOPPED: {folder / 'map.html'} exists; nothing is overwritten.")
    folder.mkdir(parents=True, exist_ok=True)
    d = m7_show._load(cfg)
    pos = pd.Series(np.arange(len(df)), index=df.video_id)
    d["map_x"], d["map_y"] = xy[pos.loc[d.video_id], 0], xy[pos.loc[d.video_id], 1]
    m7_show.map_chart(dict(cfg, out=folder), d)                      # writes folder/map.html (thumbnails: local only)
    page = folder / "map.html"
    page.write_text(page.read_text(encoding="utf-8").replace(
        "<h1>Map of all thumbnails</h1>", "<h1>Map of all thumbnails, channel-centred (each channel's average look "
        "removed)</h1>"), encoding="utf-8")
    w.written.append(page)
    return [f"V7 page: {page.relative_to(cfg['base'])} (local only)"]


# ---------- V10 k-nearest neighbours --------------------------------------------------------------------
def v10_knn(cfg, w: Writer, df, Xc, d, masks, al, k=10, n_shuffles=200) -> tuple[list, pd.DataFrame]:
    """kNN score = share of top among the k nearest top/bottom thumbnails of OTHER channels (centred space)."""
    plt = _plt()
    keep = df.label.isin(["top", "bottom"]).to_numpy()
    sub = df[keep].reset_index(drop=True)
    Z = unit(Xc[keep])
    ch = sub.channel_handle.to_numpy()
    y = (sub.label == "top").astype(int).to_numpy()
    nb = neighbours(Z, ch, k, other_channels=True)
    assert not (ch[nb] == ch[:, None]).any()                     # never a neighbour from the same channel
    score = y[nb].mean(1)
    real = m6_predict.scores(y, score, ch)
    rng = np.random.default_rng(cfg["seed"])
    sh = np.array([m6_predict.scores(ys, ys[nb].mean(1), ch)["auc"]
                   for ys in (shuffle_within(y, ch, rng) for _ in range(n_shuffles))])
    p = (1 + (sh >= real["auc"] - 1e-12).sum()) / (1 + n_shuffles)

    kn = pd.DataFrame(dict(video_id=sub.video_id, knn=score))
    d = d.merge(kn, on="video_id", how="left", validate="one_to_one")
    d["knn_rank"] = d.groupby("channel_handle").knn.rank(pct=True, method="average")
    d["knn_confident_error"] = (((d.label == "top") & (d.knn_rank <= reports.CONFIDENT))
                                | ((d.label == "bottom") & (d.knn_rank > 1 - reports.CONFIDENT)))
    rho_all = stats.spearmanr(d.knn, d.p_top).statistic
    rho_ch = np.nanmean([stats.spearmanr(g.knn, g.p_top).statistic for _, g in d.groupby("channel_handle")])
    side = float(((d["rank"] > 0.5) == (d.knn_rank > 0.5)).mean())
    ce = d.confident_error
    also = float((((d.label == "top") & (d.knn_rank <= 0.5)) | ((d.label == "bottom") & (d.knn_rank > 0.5)))[ce].mean())
    ch_auc = pd.DataFrame([dict(channel_handle=c, auc_knn=a) for c, a in m6_predict.channel_aucs(y, score, ch).items()])
    mod = pd.read_csv(cfg["out"] / "predict_channels.csv")
    mod = mod[mod.model == "fingerprint model"][["channel_handle", "auc"]].rename(columns=dict(auc="auc_model"))
    ch_auc = ch_auc.merge(mod, on="channel_handle").merge(al, on="channel_handle")
    summ = dict(k=k, auc=round(real["auc"], 4), shuffled_mean=round(sh.mean(), 4),
                shuffled_low=round(np.quantile(sh, 0.025), 4), shuffled_high=round(np.quantile(sh, 0.975), 4),
                p=round(p, 4), n_shuffles=n_shuffles, auc_new_channels=round(ch_auc[ch_auc.new].auc_knn.mean(), 4),
                new_channels_above_half=int((ch_auc[ch_auc.new].auc_knn > 0.5).sum()),
                spearman_with_p_top=round(rho_all, 4), spearman_within_channel=round(rho_ch, 4),
                same_side_of_channel_median=round(side, 4),
                knn_confident_error_share=round(d.knn_confident_error.mean(), 4),
                model_confident_errors_knn_also_wrong_side=round(also, 4))
    summ = {k_: (float(v_) if isinstance(v_, (float, np.floating)) else v_) for k_, v_ in summ.items()}
    w.csv(pd.DataFrame([summ]), "v10_knn_summary.csv", public=True)
    w.csv(ch_auc[["alias", "new", "auc_knn", "auc_model"]].round(4).sort_values("alias"), "v10_knn_channels.csv",
          public=True)
    w.csv(d[["video_id", "alias", "label", "p_top", "rank", "knn", "knn_rank", "confident_error",
             "knn_confident_error"]].round(4), "v10_knn_scores.csv", public=False)

    fig, ax = plt.subplots(figsize=(9, 3.2))
    sc = pd.read_csv(cfg["out"] / "predict_scores.csv").set_index("model").loc["fingerprint model"]
    jit = np.random.default_rng(0)
    rows = ((1, "auc_knn", summ["shuffled_low"], summ["shuffled_high"], summ["auc"], summ["shuffled_mean"]),
            (0, "auc_model", sc.shuffled_low, sc.shuffled_high, sc.auc, sc.shuffled_mean))
    for y0, col, lo, hi, mean, shm in rows:
        ax.add_patch(plt.Rectangle((lo, y0 - 0.32), hi - lo, 0.64, color=LIGHT, zorder=0))
        for new, face in ((False, "none"), (True, BLUE)):
            s_ = ch_auc[ch_auc.new == new]
            ax.scatter(s_[col], y0 + jit.uniform(-0.25, 0.25, len(s_)), s=22, facecolors=face,
                       edgecolors=BLUE if new else GREY, linewidths=1, zorder=2)
        ax.plot([mean, mean], [y0 - 0.38, y0 + 0.38], color=INK, lw=2.5, zorder=3)
        ax.text(1.005, y0, f"{mean:.3f} (shuffled {shm:.3f})", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.5, color=INK)
    ax.axvline(0.5, color=GREY, ls=":", lw=1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["the model (fingerprint)", f"look-alikes: {k} most similar\nthumbnails of other channels"])
    ax.set_xlabel("AUC per channel (0.5 = coin flip)")
    ax.set_title("dots = channels (filled = new, open = earlier) · bar = average · grey = 95% of shuffled averages",
                 loc="left", fontsize=8, fontweight="normal", color=INK2)
    fig.suptitle(f"Looking like other channels' top thumbnails predicts top: {summ['auc']:.3f} vs the model "
                 f"{sc.auc:.3f} (they agree only partly, rank correlation {rho_ch:.2f})", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v10_knn.png", public=True)
    return [f"V10: kNN {summ}"], d


# ---------- V8 concept directions -----------------------------------------------------------------------
def fold_direction(X, y, ch, check_p=None):
    """Average over the M6 folds of the unit weight vector, mapped back to fingerprint units (coef / scale).
    check_p: M6's predictions for these rows → returns the largest difference to them (same folds, same model)."""
    ws, p = [], np.zeros(len(y))
    for train, test in GroupKFold(n_splits=min(5, len(np.unique(ch)))).split(X, y, ch):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[train], y[train])
        v = m[1].coef_[0] / m[0].scale_
        ws.append(v / np.linalg.norm(v))
        p[test] = m.predict_proba(X[test])[:, 1]
    v = np.mean(ws, 0)
    diff = float(np.abs(p - check_p).max()) if check_p is not None else np.nan
    return v / np.linalg.norm(v), diff


def text_embeddings(cfg, phrases: list, dim: int) -> np.ndarray:
    """CLIP text fingerprints (unit length) of the phrases; fake mode: fixed random stand-ins."""
    if cfg["mode"] == "fake":
        return unit(np.random.default_rng(7).normal(size=(len(phrases), dim)))
    import open_clip
    import torch
    from .m3_group import load_clip
    model, _, device = load_clip(cfg)
    tok = open_clip.get_tokenizer(cfg["clip_model"])
    with torch.no_grad():
        t = model.encode_text(tok(phrases).to(device)).float().cpu().numpy()
    return unit(t)


def v8_concepts(cfg, w: Writer, df, Xc, phrases_csv: Path, n_shuffles=200) -> tuple[list, np.ndarray | None]:
    plt = _plt()
    if not phrases_csv or not Path(phrases_csv).exists():
        return [f"V8: skipped, phrase list not found ({phrases_csv})"], None
    ph = pd.read_csv(phrases_csv)
    phrases = ph.phrase.astype(str).tolist()
    cats = ph.category.astype(str).tolist() if "category" in ph else [""] * len(phrases)
    keep = df.label.isin(["top", "bottom"]).to_numpy()
    sub = df[keep].reset_index(drop=True)
    X = Xc[keep]
    y = (sub.label == "top").astype(int).to_numpy()
    ch = sub.channel_handle.to_numpy()
    pred = pd.read_csv(cfg["processed"] / "predictions.csv").set_index("video_id").p_top
    T = text_embeddings(cfg, phrases + [NEUTRAL_PHRASE], X.shape[1])
    D = unit(T[:-1] - T[-1])                        # phrase minus the neutral thumbnail phrase
    t0 = time.time()
    v, diff = fold_direction(X, y, ch, check_p=pred.loc[sub.video_id].to_numpy())
    print(f"  V8 real direction: {time.time() - t0:.1f} s · largest difference to predictions.csv {diff:.4f} "
          f"(rounding only if ≤ 0.0005)", flush=True)
    align = D @ v
    rng = np.random.default_rng(cfg["seed"])
    A = np.empty((n_shuffles, len(phrases)))
    t0 = time.time()
    for i in range(n_shuffles):
        A[i] = D @ fold_direction(X, shuffle_within(y, ch, rng), ch)[0]
        if (i + 1) % 10 == 0 or i + 1 == n_shuffles:
            el = time.time() - t0
            print(f"  V8 shuffles {i + 1}/{n_shuffles} · {el / 60:.1f} min · about "
                  f"{el / (i + 1) * (n_shuffles - i - 1) / 60:.1f} min left", flush=True)
    lo, hi = np.quantile(A, 0.025, 0), np.quantile(A, 0.975, 0)
    p = (1 + (np.abs(A) >= np.abs(align) - 1e-12).sum(0)) / (1 + n_shuffles)
    luck = float(np.quantile(np.abs(A).max(1), 0.95))
    c = pd.DataFrame(dict(category=cats, phrase=phrases, align=align, band_low=lo, band_high=hi, p=p,
                          outside_band=(align < lo) | (align > hi), beyond_luck_line=np.abs(align) > luck))
    c = c.sort_values("align", ascending=False)
    w.csv(c.round(4), "v8_concepts.csv", public=True)
    np.save(w.path("v8_direction.npy", public=False), v)

    show = pd.concat([c.head(10), c.tail(10)]).drop_duplicates("phrase").iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.8))
    for y0, r in enumerate(show.itertuples()):
        ax.plot([r.band_low, r.band_high], [y0, y0], color=LIGHT, lw=7, solid_capstyle="butt", zorder=0)
        col = BLUE if r.align > 0 else ORANGE
        ax.barh([y0], [r.align], color=col if r.outside_band else "white", edgecolor=col, height=0.55)
    ax.axvline(0, color=GREY, lw=1)
    for x in (luck, -luck):
        ax.axvline(x, color=INK2, ls="--", lw=0.8)
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(show.phrase, fontsize=8)
    ax.set_xlabel("alignment of the model's 'top' direction with the phrase (cosine)")
    ax.set_title(f"filled = outside its grey band (95% of {n_shuffles} within-channel shuffles) · dashed = luck line "
                 f"for the largest of {len(phrases)} phrases", loc="left", fontsize=8, fontweight="normal", color=INK2)
    n_out, n_luck = int(c.outside_band.sum()), int(c.beyond_luck_line.sum())
    fig.suptitle(f"Concepts along the model's top direction: {n_out} of {len(phrases)} phrases outside their shuffled "
                 f"band (~{round(0.05 * len(phrases))} by luck), {n_luck} beyond the luck line", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "v8_concepts.png", public=True)
    return [f"V8: real fit diff to predictions {diff:.4f}; top: {c.phrase.head(3).tolist()}; "
            f"bottom: {c.phrase.tail(3).tolist()}; outside band {n_out}; beyond luck {n_luck} (line {luck:.3f})"], v


# ---------- targets: what each technique says about the Phase I targets ---------------------------------
TARGETS = [("all thumbnails", None, None), ("comparison = yes", "comparison", "yes"), ("g9", "g9", None),
           ("g7", "g7", None), ("g0", "g0", None), ("g20", "g20", None)]


def targets(cfg, w: Writer, d, masks, df, Xc, v) -> list:
    pos = pd.Series(np.arange(len(df)), index=df.video_id)
    rows = []
    for label, key, val in TARGETS:
        if key is None:
            m = np.ones(len(d), bool)
            name = label
        else:
            hit = [(n, mm) for kind, n, s, k, mm in masks if k == key and (val is None or s == val)]
            if not hit:
                continue
            name, m = hit[0]
            name = f"{name} = {val}" if val else name
        s = d[m]
        am, _ = per_channel(s, "p_top")
        ak, _ = per_channel(s, "knn")
        row = dict(target=name, n=int(m.sum()), model_auc=np.mean(am) if am else np.nan, model_channels=len(am),
                   knn_auc=np.mean(ak) if ak else np.nan, mean_p_top=s.p_top.mean(), mean_knn=s.knn.mean(),
                   model_confident_errors=s.confident_error.mean(), knn_confident_errors=s.knn_confident_error.mean(),
                   both_confident_errors=(s.confident_error & s.knn_confident_error).mean())
        if v is not None:                            # does the slice's own top − bottom difference point "top"?
            Xs = Xc[pos.loc[s.video_id].to_numpy()]
            top = (s.label == "top").to_numpy()
            if top.any() and (~top).any():
                dv = Xs[top].mean(0) - Xs[~top].mean(0)
                row["v8_top_minus_bottom_alignment"] = float(dv @ v / np.linalg.norm(dv))
        rows.append(row)
    t = pd.DataFrame(rows).round(4)
    w.csv(t, "targets.csv", public=True)
    return ["targets:\n" + t.to_string(index=False)]



# ---------- prediction demo: does the model's score match reality? -------------------------------------
def v4_reliability(cfg, w: Writer, d) -> list:
    """All top/bottom thumbnails: share really top per tenth of the model's score inside the channel (public)."""
    plt = _plt()
    d = d.copy()
    d["decile"] = np.clip(np.ceil(d["rank"] * 10).astype(int), 1, 10)          # rank is in (0, 1]
    b = d.groupby("decile").label.agg(n="size", top=lambda s: (s == "top").sum()).reset_index()
    b["share_top"] = b.top / b.n
    b["half"] = 1.96 * np.sqrt(b.share_top * (1 - b.share_top) / b.n)
    w.csv(b.round(4), "v4_reliability.csv", public=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(b.decile, b.share_top, color=BLUE, width=0.7)
    ax.errorbar(b.decile, b.share_top, yerr=b.half, fmt="none", ecolor=INK2, capsize=3, lw=1)
    ax.axhline(0.5, color=INK2, ls=":", lw=1)
    ax.set_xticks(b.decile)
    ax.set_xlabel("model's score inside the channel, in tenths (1 = most bottom-like, 10 = most top-like)")
    ax.set_ylabel("share really top")
    ax.set_ylim(0, 1)
    lo, hi = b.share_top.iloc[0], b.share_top.iloc[-1]
    fig.suptitle(f"Most top-like tenth: {100 * hi:.0f}% really top; most bottom-like tenth: {100 * lo:.0f}% "
                 f"(no signal = 50%)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    ax.set_title(f"{len(d):,} thumbnails, each scored by a model that never saw its channel · bar = 95% range",
                 loc="left", fontsize=8, fontweight="normal", color=INK2)
    fig.tight_layout()
    w.png(fig, "v4_reliability.png", public=True)
    return [f"V4: share top by tenth: {b.share_top.round(3).tolist()}"]


def prediction_demo(cfg, w: Writer, d, n=100) -> list:
    """Local page: n thumbnails (spread over channels), split by the model's verdict, framed by the truth."""
    import base64
    import html as h
    from .config import abs_path
    lab = load_labeled(cfg).set_index("video_id")
    rng = np.random.default_rng(cfg["seed"])
    per = int(np.ceil(n / d.channel_handle.nunique()))
    pick = (d.groupby("channel_handle", group_keys=False)
              .apply(lambda g: g.sample(min(per, len(g)), random_state=int(rng.integers(1e9)))))
    pick = pick.sample(min(n, len(pick)), random_state=cfg["seed"]).copy()
    pick["says_top"] = pick["rank"] > 0.5                     # upper half of its channel = "top-like"
    pick["right"] = pick.says_top == (pick.label == "top")
    auc = roc_auc_score(pick.label == "top", pick["rank"])

    def card(r):
        path = abs_path(cfg, lab.loc[r.video_id, "thumb_path"])
        img = base64.b64encode(Path(path).read_bytes()).decode() if Path(path).exists() else ""
        col = BLUE if r.label == "top" else ORANGE
        return (f"<div class='c' style='border-color:{col}'><img src='data:image/jpeg;base64,{img}'>"
                f"<div>{h.escape(r.alias)} · score {r.p_top:.2f} · rank {100 * r['rank']:.0f}%<br>"
                f"really <b style='color:{col}'>{r.label}</b> {'✓' if r.right else '✗'}</div></div>")

    cols = []
    for says, title in ((True, "Model says: top-like (upper half of its channel)"),
                        (False, "Model says: bottom-like (lower half of its channel)")):
        s = pick[pick.says_top == says].sort_values("rank", ascending=not says)
        k = int((s.label == ("top" if says else "bottom")).sum())
        cols.append(f"<div class='col'><h2>{title}</h2><p>{k} of {len(s)} right</p>"
                    + "".join(card(r) for _, r in s.iterrows()) + "</div>")
    page = (f"<html><head><meta charset='utf-8'><title>Prediction demo</title><style>"
            f"body{{font-family:sans-serif;margin:20px;color:{INK}}} .wrap{{display:flex;gap:24px}}"
            f".col{{flex:1}} .c{{display:inline-block;width:200px;margin:4px;border:4px solid;font-size:12px;"
            f"vertical-align:top}} .c img{{width:200px;display:block}} .c div{{padding:3px}}</style></head><body>"
            f"<h1>Prediction demo: {len(pick)} thumbnails, model right {100 * pick.right.mean():.0f}% "
            f"(coin flip 50%), AUC {auc:.2f}</h1>"
            f"<p>Each thumbnail was scored by a model that <b>never saw its channel</b> (predictions.csv). "
            f"Frame = the truth: <b style='color:{BLUE}'>blue = top 20%</b> of its channel, "
            f"<b style='color:{ORANGE}'>orange = bottom 20%</b>. Rank = position of the score inside the channel "
            f"(100% = most top-like). A hint, not a verdict. LOCAL ONLY: thumbnails belong to their creators.</p>"
            f"<div class='wrap'>{''.join(cols)}</div></body></html>")
    w.text(page, "prediction_demo.html", public=False)
    return [f"demo: {len(pick)} thumbnails, right {pick.right.mean():.3f}, AUC {auc:.3f}"]

# ---------- privacy check of the public folder -----------------------------------------------------------
def privacy_check(w, df: pd.DataFrame, folder: Path | None = None) -> list:
    """Public text files must not contain a channel handle, a video id or a title."""
    folder = folder or w.dir / "public"
    handles = {h.lower() for h in df.channel_handle} | {h.lower().lstrip("@") for h in df.channel_handle}
    ids = set(df.video_id.astype(str))
    titles = {t.lower() for t in df.get("title", pd.Series(dtype=str)).dropna().astype(str) if len(t) >= 15}
    bad = []
    for p in sorted(folder.rglob("*")):
        if p.suffix not in (".csv", ".md", ".txt"):
            continue
        txt = p.read_text(encoding="utf-8")
        low = txt.lower()
        words = set(re.findall(r"[@\w.-]+", low))
        if words & handles:
            bad.append(f"{p.name}: channel handle")
        if any(i in txt for i in ids):
            bad.append(f"{p.name}: video id")
        if any(t in low for t in titles):
            bad.append(f"{p.name}: title")
    if bad:
        raise SystemExit("STOPPED, public files are not clean: " + "; ".join(bad))
    n = len([p for p in folder.rglob("*") if p.is_file()])
    return [f"privacy check: {n} public files, no handle / id / title found"]


# ---------- publish: chosen public files → results/<run>/ (plain names, never overwrites) ------------------
PUBLISH = {  # file written in viz/a<N>/public/ → path in results/run-<id>/
    "v1_funnel.png": "figures/dataset_funnel.png", "v1_funnel.csv": "tables/dataset_funnel.csv",
    "v2_models.png": "figures/model_vs_shuffled.png", "v2_model_scores.csv": "tables/models.csv",
    "v2_model_channels.csv": "tables/model_by_channel.csv",
    "v6_top_vs_bottom.png": "figures/top_vs_bottom.png", "v6_compare_both_rules.csv": "tables/top_vs_bottom.csv",
    "v3_slices.png": "figures/model_score_by_element.png", "v3_slices_ci.csv": "tables/model_by_slice.csv",
    "v4_reliability.png": "figures/model_right_by_confidence.png",
    "v4_reliability.csv": "tables/model_right_by_confidence.csv",
    "v5_channel_spread.png": "figures/channel_spread.png", "v5_channel_spread.csv": "tables/channel_spread.csv",
    "v7_map_cells.png": "figures/map_raw_vs_centred.png",
    "v7_neighbour_channel_share.csv": "tables/map_same_channel_neighbours.csv", "v7_map_areas.csv": "tables/map_areas.csv",
    "v10_knn.png": "figures/lookalikes_vs_model.png", "v10_knn_summary.csv": "tables/lookalikes.csv",
    "v10_knn_channels.csv": "tables/lookalikes_by_channel.csv", "targets.csv": "tables/phase1_targets.csv",
}


def publish(cfg, sources: list, mapping: dict | None = None) -> Path:
    """Copy the chosen public files of viz/<source>/public/ (first source that has the file wins) into
    results/run-<id>/figures/ and tables/. Stops before copying anything if a target file exists."""
    import shutil
    dest = cfg["base"] / "results" / f"run-{cfg['run_id']}"
    plan, missing = [], []
    for src, rel in (mapping or PUBLISH).items():
        hit = next((cfg["out"] / "viz" / s / "public" / src for s in sources
                    if (cfg["out"] / "viz" / s / "public" / src).exists()), None)
        (plan.append((hit, dest / rel)) if hit else missing.append(src))
    clash = [str(t) for _, t in plan if t.exists()]
    if clash:
        raise SystemExit(f"STOPPED: {len(clash)} file(s) exist in {dest}; nothing is overwritten (e.g. {clash[0]}).")
    for f, t in plan:
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        print(f"  {f.relative_to(cfg['base'])} → {t.relative_to(cfg['base'])}")
    if missing:
        print(f"  not found in {sources}: {missing}")
    print("\n".join(privacy_check(None, load_labeled(cfg), dest)))
    return dest


# ---------- entry points --------------------------------------------------------------------------------
def run(cfg, part="all", first_new=14, frozen=None, archive=None, phrases=None, into=None, k=10,
        knn_shuffles=200, concept_shuffles=200, sources=None, occ_group=9, occ_n=150, occ_grid=None) -> Path:
    if part == "publish":
        return publish(cfg, sources or [])
    if part == "publish-tests":                     # new public files of the tests on real thumbnails
        return publish(cfg, sources or [], PUBLISH_TESTS)
    w = Writer(cfg, into)
    print(f"writing to {w.dir}", flush=True)
    if part in TEST_PARTS:                          # tests on real thumbnails (own entry point)
        return run_tests(cfg, w, part, first_new, occ_group, occ_n, occ_grid, sources)
    df = load_labeled(cfg)
    al = alias_info(cfg, df.channel_handle, first_new)
    notes = []
    fixed, new, fz = load_compare(cfg, frozen)
    t = verdicts(fixed, new, fz)
    d, masks = slice_table(cfg)
    if part in ("phase1", "all", "fast"):
        notes += check_archive(cfg, archive)
        notes += v1_funnel(cfg, w, df, df.channel_handle.nunique())
        notes += v2_models(cfg, w, al)
        notes += v6_compare(cfg, w, t, fz is not None, int(al.new.sum()))
        notes += v3_slices(cfg, w, d, masks, t)
        notes += v5_spread(cfg, w, t)
    if part in ("demo", "all", "fast"):
        notes += v4_reliability(cfg, w, d)
        notes += prediction_demo(cfg, w, d)
    if part in ("phase2", "all", "fast"):
        t0 = time.time()
        df2, X, Xc = fingerprints(cfg)
        notes += v7_map(cfg, w, df2, X, Xc, al, k)
        print(f"  V7 done ({time.time() - t0:.0f} s)", flush=True)
        n10, d = v10_knn(cfg, w, df2, Xc, d, masks, al, k, knn_shuffles)
        notes += n10
        print(f"  V10 done ({time.time() - t0:.0f} s)", flush=True)
        n8, v = (["V8: not run (part fast)"], None) if part == "fast" else \
            v8_concepts(cfg, w, df2, Xc, phrases, concept_shuffles)
        notes += n8
        notes += targets(cfg, w, d, masks, df2, Xc, v)
    notes += privacy_check(w, df)
    w.text("\n".join(notes) + "\n", f"notes_{part}.txt", public=False)   # one per part: --into never collides
    print("\n".join(notes))
    print(f"\nnew files ({len(w.written)}):")
    for p in w.written:
        print(f"  {p.relative_to(cfg['base'])}")
    return w.dir


# ========== tests on real thumbnails: facts, middle-thumbnail test, occlusion, explanation cards ==========
# Every score below comes from the M6 fold model that never saw the thumbnail's channel (same folds, same
# settings; the refit is checked against predictions.csv). Channel centring uses the channel average of the
# stored fingerprints (all thumbnails of the channel, no labels), exactly as in M6.
GRID = 7                     # CLIP ViT-B/32 sees the 224 x 224 input as 7 x 7 patches of 32 px
CELL = 224 // GRID


def fold_models(X, y, ch):
    """The M6 fold models (GroupKFold by channel, same settings) → ({channel: model}, p for the rows)."""
    by_channel, p = {}, np.zeros(len(y))
    for train, test in GroupKFold(n_splits=min(5, len(np.unique(ch)))).split(X, y, ch):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[train], y[train])
        p[test] = m.predict_proba(X[test])[:, 1]
        by_channel.update({c: m for c in np.unique(ch[test])})
    return by_channel, p


class Scorer:
    """Fingerprint → p_top with the fold model that never saw the channel (the path of M6)."""

    def __init__(self, cfg, shuffled_seed: int | None = None):
        self.df = load_labeled(cfg)
        self.X = load_fingerprints(cfg, self.df.video_id).astype("float64")
        chans = self.df.channel_handle.to_numpy()
        self.mean = {c: self.X[chans == c].mean(0) for c in np.unique(chans)}   # channel average (all labels)
        self.Xc = self.X - np.stack([self.mean[c] for c in chans])               # = centre_by_channel
        keep = self.df.label.isin(["top", "bottom"]).to_numpy()
        y = (self.df.label[keep] == "top").astype(int).to_numpy()
        ch = chans[keep]
        if shuffled_seed is not None:                                            # noise reference model
            y = shuffle_within(y, ch, np.random.default_rng(shuffled_seed))
        self.train = (self.Xc[keep], y, ch)
        self.models, p = fold_models(self.Xc[keep], y, ch)
        self.refit_diff = np.nan
        if shuffled_seed is None and (cfg["processed"] / "predictions.csv").exists():
            pred = pd.read_csv(cfg["processed"] / "predictions.csv").set_index("video_id").p_top
            self.refit_diff = float(np.abs(p - pred.loc[self.df.video_id[keep]].to_numpy()).max())
        self.row = pd.Series(np.arange(len(self.df)), index=self.df.video_id)

    def shuffled_models(self, seed: int) -> dict:
        """Fold models fit on top/bottom labels shuffled inside each channel (noise reference)."""
        X, y, ch = self.train
        return fold_models(X, shuffle_within(y, ch, np.random.default_rng(seed)), ch)[0]

    def p_top(self, F, channel, models: dict | None = None) -> np.ndarray:
        """Raw fingerprints F (rows) of thumbnails from `channel` → p_top (fold model that never saw the channel)."""
        m = (models or self.models)[channel]
        return m.predict_proba(np.asarray(F, "float64") - self.mean[channel])[:, 1]

    def stored_p(self, video_ids) -> np.ndarray:
        r = self.row.loc[list(video_ids)].to_numpy()
        ch = self.df.channel_handle.to_numpy()[r]
        out = np.empty(len(r))
        for c in np.unique(ch):
            m = ch == c
            out[m] = self.models[c].predict_proba(self.Xc[r[m]])[:, 1]
        return out


class Encoder:
    """Thumbnail → the 224 x 224 CLIP input (as in M3: black bars to square, CLIP's resize + normalisation)
    → fingerprint. Occlusion sets a cell to 0 in the normalised input = CLIP's mean colour.
    Fake mode: no torch; the input is a numpy copy and the 'fingerprint' is the fake pixel stand-in."""

    MEAN = np.array([0.48145466, 0.4578275, 0.40821073])      # CLIP's normalisation (OpenAI mean / std)
    STD = np.array([0.26862954, 0.26130258, 0.27577711])

    def __init__(self, cfg):
        from .m3_group import pad_square
        self.cfg, self.pad, self.fake = cfg, pad_square, cfg["mode"] == "fake"
        if not self.fake:
            import torch
            from .m3_group import load_clip
            self.torch = torch
            self.model, self.preprocess, self.device = load_clip(cfg)

    def load(self, paths):
        from PIL import Image
        imgs = [self.pad(Image.open(p).convert("RGB")) for p in paths]
        if not self.fake:
            return self.torch.stack([self.preprocess(i) for i in imgs])
        a = np.stack([np.asarray(i.resize((224, 224), Image.BICUBIC), "float64") / 255 for i in imgs])
        return ((a - self.MEAN) / self.STD).transpose(0, 3, 1, 2)

    def encode(self, x, batch: int = 64) -> np.ndarray:
        if self.fake:
            from PIL import Image
            out = []
            for a in x:                              # undo the normalisation, cut the bars, 16 x 9 pixels
                img = np.clip((a.transpose(1, 2, 0) * self.STD + self.MEAN) * 255, 0, 255).astype("uint8")
                band = img[49:175]
                f = np.asarray(Image.fromarray(band).resize((16, 9)), "float32").ravel() / 255
                out.append(f / max(np.linalg.norm(f), 1e-12))
            return np.stack(out).astype("float64")
        feats = []
        with self.torch.no_grad():
            for i in range(0, len(x), batch):
                f = self.model.encode_image(x[i:i + batch].to(self.device))
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.float().cpu().numpy())
        return np.vstack(feats).astype("float64")

    def copy(self, x, n: int):
        return x.repeat(n, 1, 1, 1) if not self.fake else np.repeat(x, n, axis=0)

    @staticmethod
    def grey(x, i: int, cells) -> None:
        for c in cells:
            r, k = divmod(int(c), GRID)
            x[i, :, r * CELL:(r + 1) * CELL, k * CELL:(k + 1) * CELL] = 0


def visible_rows(w: int, h: int) -> tuple:
    """Rows of the 224 input that hold the picture (the rest are the black bars added by M3)."""
    band = 224 * min(w, h) / max(w, h)
    return (224 - band) / 2, (224 + band) / 2


def facts(cfg, w: Writer, n: int = 5) -> list:
    """Before occlusion: thumbnail sizes and what CLIP sees, round trip of n fingerprints, refit check, timing."""
    from PIL import Image
    from .config import abs_path
    t0 = time.time()
    sc = Scorer(cfg)
    df = sc.df
    lines = [f"refit of the M6 folds: largest difference to predictions.csv = {sc.refit_diff:.4f} "
             f"(rounding only if <= 0.0005) · {time.time() - t0:.0f} s"]
    sizes = pd.Series([Image.open(abs_path(cfg, p)).size for p in df.thumb_path]).value_counts()
    lines.append("thumbnail sizes: " + ", ".join(f"{a}x{b}: {c}" for (a, b), c in sizes.items()))
    (tw, th) = sizes.index[0]
    lo, hi = visible_rows(tw, th)
    bars = [r for r in range(GRID) if (r + 1) * CELL <= lo or r * CELL >= hi]
    part = [r for r in range(GRID) if r not in bars and (r * CELL < lo or (r + 1) * CELL > hi)]
    lines.append(f"{tw}x{th} → black bars to {max(tw, th)}x{max(tw, th)} (no crop) → 224x224: picture in rows "
                 f"{lo:.0f}–{hi:.0f}; grid rows only bars: {bars}; partly bars: {part}")
    enc = Encoder(cfg)
    if not enc.fake:
        lines.append(f"CLIP preprocess: {enc.preprocess}".replace("\n", " "))
    rng = np.random.default_rng(cfg["seed"])
    pick = df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)]
    paths = [abs_path(cfg, p) for p in pick.thumb_path]
    F_new = enc.encode(enc.load(paths))                                   # the path occlusion will use
    if enc.fake:
        from .m3_group import fake_fingerprints
        F_m3 = fake_fingerprints(paths).astype("float64")                  # what M3 did in fake mode
    else:
        from .m3_group import clip_fingerprints
        F_m3 = clip_fingerprints(paths, cfg, (enc.model, enc.preprocess, enc.device)).astype("float64")
    F_old = sc.X[sc.row.loc[pick.video_id].to_numpy()]
    rows = []
    for i, (vid, c) in enumerate(zip(pick.video_id, pick.channel_handle)):
        p_old = sc.p_top(F_old[i:i + 1], c)[0]
        rows.append(dict(thumbnail=i + 1, m3_code_max_abs=np.abs(F_m3[i] - F_old[i]).max(),
                         occlusion_path_max_abs=np.abs(F_new[i] - F_old[i]).max(),
                         occlusion_path_cosine=float(F_new[i] @ F_old[i]),
                         p_top_stored=p_old, p_top_recomputed=sc.p_top(F_new[i:i + 1], c)[0]))
    rt = pd.DataFrame(rows)
    rt["p_top_diff"] = (rt.p_top_recomputed - rt.p_top_stored).abs()
    w.csv(rt.round(6), "facts_round_trip.csv", public=False)
    lines.append("round trip (5 thumbnails, seed 42):\n" + rt.round(6).to_string(index=False))
    if enc.fake:                                 # the fake stand-in encoder is only approximate: check M3's path
        ok = rt.m3_code_max_abs.max() < 1e-6
        lines.append(f"round trip (fake mode, M3 code path) {'PASSES' if ok else 'FAILS'}: largest difference "
                     f"{rt.m3_code_max_abs.max():.2e}; the occlusion path uses a stand-in encoder in fake mode")
    else:
        ok = rt.p_top_diff.max() < 0.005 and rt.occlusion_path_cosine.min() > 0.999
        lines.append(f"round trip {'PASSES' if ok else 'FAILS'}: largest p_top difference {rt.p_top_diff.max():.5f} "
                     f"(limit 0.005), lowest cosine {rt.occlusion_path_cosine.min():.6f} (limit 0.999)")
    if not enc.fake:                                                    # seconds per CLIP forward pass
        x = enc.load(paths[:1])
        enc.encode(x)                                                    # warm-up
        t = time.time()
        for _ in range(10):
            enc.encode(x)
        one = (time.time() - t) / 10
        xb = enc.copy(x, 1 + GRID * GRID)
        t = time.time()
        for _ in range(3):
            enc.encode(xb)
        fifty = (time.time() - t) / 3
        n_pass = 6 * 150 * (1 + GRID * GRID + 2)
        lines.append(f"timing on {enc.device}: 1 image {one:.4f} s · batch of 50 {fifty:.3f} s "
                     f"({fifty / 50:.4f} s per image) → occlusion (≤ 6 sets x 150, 52 inputs each = {n_pass:,} "
                     f"inputs) ≈ {n_pass / 50 * fifty / 60:.0f} min")
    return lines



# ---------- middle-thumbnail test: does the score also order the middle videos? ----------------------------
def spearman_rows(pr, rr) -> float:
    """Spearman correlation from two rank vectors = Pearson correlation of the ranks."""
    a, b = pr - pr.mean(), rr - rr.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def middle_test(cfg, w: Writer, first_new: int, n_shuffles: int = 1000) -> list:
    """Middle thumbnails (never used to train or evaluate M6): per channel, Spearman rho between p_top (fold model
    that never saw the channel) and log(views ratio). Headline = mean rho over channels with a 95% t-interval;
    check = ratios shuffled within each channel n_shuffles times (band and one-sided p); same for the new channels."""
    plt = _plt()
    sc = Scorer(cfg)
    lines = [f"refit difference to predictions.csv: {sc.refit_diff:.4f} (rounding only if <= 0.0005)"]
    mid = sc.df[sc.df.label == "middle"].copy()
    mid["p_top"] = sc.stored_p(mid.video_id)
    mid["log_ratio"] = np.log(mid.ratio.astype(float))
    al = alias_info(cfg, sc.df.channel_handle, first_new).set_index("channel_handle")
    rows, ranks = [], []
    for c in sorted(mid.channel_handle.unique(), key=lambda h: al.alias[h]):      # channels in alias order
        g = mid[mid.channel_handle == c]
        if len(g) < 3:
            continue
        pr, rr = stats.rankdata(g.p_top), stats.rankdata(g.log_ratio)
        rows.append(dict(alias=al.alias[c], new=bool(al.new[c]), n_middle=len(g), rho=spearman_rows(pr, rr)))
        ranks.append((pr, rr))
    per = pd.DataFrame(rows)
    rng = np.random.default_rng(cfg["seed"])
    sh = np.empty((n_shuffles, len(ranks)))
    for i in range(n_shuffles):
        sh[i] = [spearman_rows(pr, rng.permutation(rr)) for pr, rr in ranks]
    summary = []
    for view, m in (("all channels", np.ones(len(per), bool)), ("new channels", per.new.to_numpy())):
        r = per.rho[m].to_numpy()
        mean, lo, hi = mean_ci(r)
        s = sh[:, m].mean(1)
        p = (1 + (s >= mean - 1e-12).sum()) / (1 + n_shuffles)
        summary.append(dict(view=view, channels=int(m.sum()), thumbnails=int(per.n_middle[m].sum()),
                            mean_rho=mean, ci_low=lo, ci_high=hi, shuffled_mean=s.mean(),
                            shuffled_low=np.quantile(s, 0.025), shuffled_high=np.quantile(s, 0.975), p_one_sided=p,
                            channels_above_0=int((r > 0).sum()), n_shuffles=n_shuffles))
    sm = pd.DataFrame(summary)
    out = pd.concat([sm.assign(row="summary"), per.assign(row="channel", view=np.where(per.new, "new", "earlier"))],
                    ignore_index=True)
    cols = ["row", "view", "alias", "new", "channels", "thumbnails", "n_middle", "rho", "mean_rho", "ci_low",
            "ci_high", "shuffled_mean", "shuffled_low", "shuffled_high", "p_one_sided", "channels_above_0",
            "n_shuffles"]
    w.csv(out[cols].round(4), "middle_test.csv", public=True)

    fig, ax = plt.subplots(figsize=(9, 3.2))
    jit = np.random.default_rng(0)                    # jitter only
    for y, r in zip((1, 0), sm.itertuples()):
        m = np.ones(len(per), bool) if r.view == "all channels" else per.new.to_numpy()
        ax.add_patch(plt.Rectangle((r.shuffled_low, y - 0.3), r.shuffled_high - r.shuffled_low, 0.6,
                                   color=LIGHT, zorder=0))
        for new, face in ((False, "none"), (True, BLUE)):
            q = per[m & (per.new.to_numpy() == new)]
            ax.scatter(q.rho, y + jit.uniform(-0.22, 0.22, len(q)), s=20, facecolors=face,
                       edgecolors=BLUE if new else GREY, linewidths=1, zorder=2)
        ax.plot([r.ci_low, r.ci_high], [y + 0.38, y + 0.38], color=INK, lw=2, zorder=3)
        ax.scatter([r.mean_rho], [y + 0.38], color=INK, s=30, zorder=3)
        ax.text(1.005, y, f"mean {r.mean_rho:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f})\n"
                          f"shuffled {r.shuffled_low:+.3f} to {r.shuffled_high:+.3f}, p = {r.p_one_sided:.3f}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    ax.axvline(0, color=GREY, ls=":", lw=1)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([f"all {sm.channels[0]} channels", f"{sm.channels[1]} new channels"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Spearman correlation inside a channel: model score (p_top) vs log(views ratio), middle thumbnails")
    ax.set_title("dot = channel (filled = new, open = earlier) · black = mean with 95% bar over channels · "
                 "grey = 95% of means with ratios shuffled inside channels", loc="left", fontsize=8,
                 fontweight="normal", color=INK2)
    a = sm.iloc[0]
    ok = a.ci_low > 0
    fig.suptitle(("Middle thumbnails: the model's score also orders ordinary videos" if ok else
                  "Middle thumbnails: no evidence that the score orders ordinary videos")
                 + f" (mean rho {a.mean_rho:+.3f})", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "middle_test.png", public=True)
    w.csv(mid[["video_id", "channel_handle", "p_top", "ratio"]], "middle_scores.csv", public=False)
    lines.append("middle-thumbnail test:\n" + sm.round(4).to_string(index=False))
    lines.append("reading: " + ("mean rho > 0 with the bar above 0: the model's top/bottom signal also "
                                           "orders ordinary videos" if ok else "no evidence beyond the extremes"))
    return lines



# ---------- occlusion on the picture only (black bars never greyed) --------------------------------------
# Single squares: the picture part of the 224 x 224 input (rows 49-175 for 320 x 180) is cut into COLS x ROWS squares
# (see below). Each square is greyed alone (CLIP's mean colour); the change of the score is kept per square.
# Deletion steps k = 1..5, each k its own result: the k most important squares of the map greyed together, compared
# with k squares in random order and in the order of a noise model's map (model fit on labels shuffled inside
# channels). "Drop" = how far the model's log-odds move away from its own call (towards the other side).
# Validation = the planted test (a square we paste ourselves must be found). Occlusion results are reported only if
# it passes. The deletion steps are a DESCRIPTION, not a validation: at k = 1 the map's square is by construction the
# single square that moves the score most, so "map > random" at k = 1 is automatic; k = 2..5 are not automatic.
# Model dependence (description): per thumbnail, rank correlation between the map of the real model and the map of
# the noise model; near 0 = the map reflects what this model learned, not only how CLIP reacts to a grey square.
COLS, ROWS, KMAX = 9, 5, 5      # 9 x 5 squares of about 25 px of the 224 input (about 36 x 36 px of the thumbnail):
                                # one square covers up to about 2/3 of the 32 px planted square
PLANTED_AUC = 0.9                     # the mini-model must detect the pasted square (else the test says nothing)
PLANTED_HINT, PLANTED_RELIABLE = 0.55, 0.70   # hit-rate levels; below 0.55 but
                                              # above chance = "signal, not usable per map"
MAIN_SETS = ("confident-right top", "confident-right bottom", "confident-wrong top", "confident-wrong bottom")
RED = (np.array([1.0, 0.0, 0.0]) - np.array([0.48145466, 0.4578275, 0.40821073])) / np.array(
    [0.26862954, 0.26130258, 0.27577711])            # pure red in CLIP's normalised input


def picture_squares(w: int = 320, h: int = 180, cols: int | None = None, rows: int | None = None) -> list:
    """(top, bottom, left, right) of each square of the picture part of the 224 input, row by row."""
    cols, rows = cols or COLS, rows or ROWS                      # the grid in use (set by --occ-grid)
    lo, hi = visible_rows(w, h)
    re = np.round(np.linspace(lo, hi, rows + 1)).astype(int)
    ce = np.round(np.linspace(0, 224, cols + 1)).astype(int)
    return [(re[r], re[r + 1], ce[c], ce[c + 1]) for r in range(rows) for c in range(cols)]


def fill(x, i: int, box, value=None) -> None:
    """Set the box of input i to CLIP's mean colour (0 after normalisation) or to `value` (3 numbers)."""
    t, b, l, r = box
    if value is None:
        x[i, :, t:b, l:r] = 0
    else:
        for c in range(3):
            x[i, c, t:b, l:r] = float(value[c])


def logit_of(models: dict, mean: dict, F, channel) -> np.ndarray:
    return models[channel].decision_function(np.asarray(F, "float64") - mean[channel])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def occlusion_sets(cfg, d: pd.DataFrame, group: int, n: int = 150) -> dict:
    """The thumbnail sets (top/bottom only), at most n each, seed 42; confident = lowest / highest 20% in channel."""
    c = reports.CONFIDENT
    top, bot = d.label == "top", d.label == "bottom"
    hi, lo = d["rank"] > 1 - c, d["rank"] <= c
    masks = {"confident-right top": top & hi, "confident-right bottom": bot & lo,
             "confident-wrong top": top & lo, "confident-wrong bottom": bot & hi,
             "comparison = yes": d.get("has_comparison", pd.Series(False, index=d.index)).astype(bool),
             f"g{group}": d.group == group}
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for name, m in masks.items():
        ids = d.video_id[m.to_numpy()].to_numpy()
        out[name] = np.sort(rng.choice(ids, size=min(n, len(ids)), replace=False)) if len(ids) else ids
    return out


def latest_planted(cfg) -> str:
    """'passed' / 'failed' / 'not run' from the newest planted test in outputs/<run>/viz/."""
    notes = sorted((cfg["out"] / "viz").glob("*/notes_planted.txt"), key=lambda p: p.stat().st_mtime)
    if not notes:
        return "not run"
    return "passed" if "PLANTED TEST PASSES" in notes[-1].read_text() else "failed"


# ---------- planted test: can occlusion find a square that we put there ourselves? ------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """95% range of a share k / n (Wilson interval)."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def square_map(encode, copy, x, sq, score) -> np.ndarray:
    """Greying each square alone: score(original) - score(square greyed), one value per square.
    encode: inputs → fingerprints · copy: (x, n) → n copies · score: fingerprints → numbers."""
    xb = copy(x, 1 + len(sq))
    for j, box in enumerate(sq):
        fill(xb, j + 1, box)
    L = score(encode(xb))
    return L[0] - L[1:]


def overlaps(sq, t, l, size) -> np.ndarray:
    """Which squares overlap the box (t, l, size)."""
    return np.array([b > t and a < t + size and r > l and le < l + size for a, b, le, r in sq])


def planted(cfg, w: Writer, n_train: int = 400, n_test: int = 200, size: int = 32) -> list:
    """A red square (size x size px of the 224 input, about 46 px of the thumbnail) is pasted at a random place of
    the picture in half of n_train + n_test random thumbnails (seed 42). A mini-model of the same type as M6
    (standard scaling + logistic regression, C = 0.1, on CLIP fingerprints) learns 'square or not' on n_train;
    on the held-out pasted thumbnails occlusion must find the square.
    Levels (top square on the pasted square): 95% range not above chance = no signal · above chance = signal, not
    usable per map · >= PLANTED_HINT = usable as a hint · >= PLANTED_RELIABLE = reliable. Needs AUC >= PLANTED_AUC.
    Occlusion results may be shown only from "usable as a hint" on."""
    from .config import abs_path
    plt = _plt()
    t0 = time.time()
    df = load_labeled(cfg)
    rng = np.random.default_rng(cfg["seed"])
    n = min(n_train + n_test, len(df))
    pick = df.iloc[rng.choice(len(df), size=n, replace=False)].reset_index(drop=True)
    has = np.zeros(n, bool)
    has[rng.choice(n, size=n // 2, replace=False)] = True
    lo, hi = visible_rows(320, 180)
    pos = np.stack([rng.integers(int(np.ceil(lo)), int(hi) - size + 1, n), rng.integers(0, 224 - size + 1, n)], 1)
    enc = Encoder(cfg)
    F = []
    for s in range(0, n, 50):
        x = enc.load([abs_path(cfg, p) for p in pick.thumb_path[s:s + 50]])
        for j in range(len(x)):
            if has[s + j]:
                t, l = pos[s + j]
                fill(x, j, (t, t + size, l, l + size), RED)
        F.append(enc.encode(x))
    F = np.vstack(F)
    n_tr = int(round(n * n_train / (n_train + n_test)))          # same share on small (fake) data
    tr, te = np.arange(n) < n_tr, np.arange(n) >= n_tr
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(F[tr], has[tr])
    auc = roc_auc_score(has[te], model.decision_function(F[te])) if len(set(has[te])) == 2 else np.nan
    sq = picture_squares()
    rows, example = [], None
    for i in np.where(te & has)[0]:
        x = enc.load([abs_path(cfg, pick.thumb_path[i])])
        t, l = pos[i]
        fill(x, 0, (t, t + size, l, l + size), RED)
        ev = square_map(enc.encode, enc.copy, x, sq, model.decision_function)   # how much greying lowers "square"
        over = overlaps(sq, t, l, size)
        top = int(np.argmax(ev))
        rows.append(dict(hit_top1=bool(over[top]), hit_top3=bool(over[np.argsort(-ev)[:3]].any()),
                         chance_top1=float(over.mean()), squares_on_paste=int(over.sum())))
        if example is None:
            example = (i, ev, over)
    r = pd.DataFrame(rows)
    hit = float(r.hit_top1.mean()) if len(r) else np.nan
    chance = float(r.chance_top1.mean()) if len(r) else np.nan
    lo95, hi95 = wilson(int(r.hit_top1.sum()), len(r)) if len(r) else (np.nan, np.nan)
    if not auc >= PLANTED_AUC:
        level = "test not usable (mini-model does not detect the square)"
    elif not lo95 > chance:
        level = "no signal"
    elif hit < PLANTED_HINT:
        level = "signal, not usable per map"
    elif hit < PLANTED_RELIABLE:
        level = "usable as a hint"
    else:
        level = "reliable"
    ok = level in ("usable as a hint", "reliable")
    summ = pd.DataFrame([dict(thumbnails_train=int(tr.sum()), thumbnails_test=int(te.sum()), pasted_test=len(r),
                              square_px_of_224=size, grid=f"{COLS} x {ROWS}", detection_auc_test=auc,
                              auc_limit=PLANTED_AUC, top1_on_square=hit, top1_low95=lo95, top1_high95=hi95,
                              hint_level=PLANTED_HINT, reliable_level=PLANTED_RELIABLE, level=level,
                              top3_on_square=float(r.hit_top3.mean()) if len(r) else np.nan,
                              chance_top1=chance, usable=ok)])
    w.csv(summ.round(4), "planted_summary.csv", public=True)
    lines = ["planted test:\n" + summ.round(4).to_string(index=False),
             ("PLANTED TEST PASSES" if ok else "PLANTED TEST FAILS") +
             f" (level: {level}): grid {COLS} x {ROWS} · detection AUC {auc:.3f} (limit {PLANTED_AUC}) · top square "
             f"on the pasted square {hit:.0%} (95% range {lo95:.0%}–{hi95:.0%}; chance {chance:.0%}; levels: hint "
             f"{PLANTED_HINT:.0%}, reliable {PLANTED_RELIABLE:.0%}) · {time.time() - t0:.0f} s"]
    if example is not None:                                      # local: one real thumbnail with the pasted square
        i, ev, over = example
        x = enc.load([abs_path(cfg, pick.thumb_path[i])])
        t, l = pos[i]
        fill(x, 0, (t, t + size, l, l + size), RED)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
        pic = input_picture(enc, x)
        a1.imshow(pic[int(lo):int(hi)])
        a1.set_title("thumbnail with the pasted red square (picture part of the CLIP input)", loc="left", fontsize=9)
        a2.imshow(pic[int(lo):int(hi)])
        draw_squares(a2, sq, ev, lo, signed=False)
        a2.set_title("occlusion map of the mini-model (darker = greying this square lowers 'square' more)", loc="left",
                     fontsize=9)
        for a in (a1, a2):
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle("LOCAL ONLY · planted test example", x=0.01, ha="left", fontsize=10, fontweight="bold")
        fig.tight_layout()
        w.png(fig, "planted_example_local.png", public=False)
    return lines


def input_picture(enc, x) -> np.ndarray:
    """The normalised 224 x 224 input back to an RGB picture (what CLIP sees)."""
    a = x[0] if enc.fake else x[0].cpu().numpy()
    return np.clip(a.transpose(1, 2, 0) * Encoder.STD + Encoder.MEAN, 0, 1)


def draw_squares(ax, sq, values, lo, signed=True, alpha=0.55):
    """Colour each picture square by its value (signed: blue > 0, orange < 0; else one colour), to scale."""
    from matplotlib.patches import Rectangle
    lim = max(1e-12, float(np.abs(values).max()))
    for (t, b, l, r), v in zip(sq, values):
        if signed:
            col, a = (BLUE if v > 0 else ORANGE), alpha * min(1, abs(v) / lim)
        else:
            col, a = BLUE, alpha * max(0, v) / lim
        ax.add_patch(Rectangle((l - 0.5, t - lo - 0.5), r - l, b - t, color=col, alpha=a, lw=0))
        ax.add_patch(Rectangle((l - 0.5, t - lo - 0.5), r - l, b - t, fill=False, ec="white", lw=0.3, alpha=0.6))


# ---------- occlusion on the real model -------------------------------------------------------------------
def occlusion(cfg, w: Writer, first_new: int, group: int = 9, n: int = 150) -> list:
    from .config import abs_path
    plt = _plt()
    t0 = time.time()
    sc = Scorer(cfg)
    noise = sc.shuffled_models(1000)                             # one noise model (labels shuffled in channels)
    d, _ = slice_table(cfg)
    sets = occlusion_sets(cfg, d, group, n)
    lab = sc.df.set_index("video_id")
    sq = picture_squares()
    lo, _ = visible_rows(320, 180)
    enc = Encoder(cfg)
    rng = np.random.default_rng(cfg["seed"])
    vids = sorted(set(np.concatenate(list(sets.values())))) if sets else []
    per, single = {}, {}
    t1 = time.time()
    for i, v in enumerate(vids):
        ch = lab.channel_handle[v]
        x = enc.load([abs_path(cfg, lab.thumb_path[v])])
        xb = enc.copy(x, 1 + len(sq))
        for j, box in enumerate(sq):
            fill(xb, j + 1, box)
        F = enc.encode(xb)
        L = logit_of(sc.models, sc.mean, F, ch)
        Ln = logit_of(noise, sc.mean, F, ch)
        s, sn = (1.0 if L[0] >= 0 else -1.0), (1.0 if Ln[0] >= 0 else -1.0)
        ev, evn = s * (L[0] - L[1:]), sn * (Ln[0] - Ln[1:])     # evidence for the model's own call per square
        orders = {"map": np.argsort(-ev), "noise model": np.argsort(-evn), "random": rng.permutation(len(sq))}
        xd = enc.copy(x, 3 * KMAX)
        for o, order in enumerate(orders.values()):
            for k in range(1, KMAX + 1):
                for j in order[:k]:
                    fill(xd, o * KMAX + k - 1, sq[j])
        Ld = logit_of(sc.models, sc.mean, enc.encode(xd), ch).reshape(3, KMAX)
        p0 = sigmoid(L[0])
        per[v] = dict(drop=s * (L[0] - Ld), drop_p=s * (p0 - sigmoid(Ld)), call=s,
                      rho_noise=spearman_rows(stats.rankdata(ev), stats.rankdata(evn)))
        single[v] = dict(dp=p0 - sigmoid(L[1:]), ev=ev, p0=p0)    # dp > 0: greying lowered the score
        if (i + 1) % 50 == 0 or i + 1 == len(vids):
            el = time.time() - t1
            print(f"  occluded {i + 1}/{len(vids)} · {el / 60:.1f} min · about "
                  f"{el / (i + 1) * (len(vids) - i - 1) / 60:.1f} min left", flush=True)

    # deletion steps: each k its own result (all occluded thumbnails), plus the same per set (descriptive)
    names = ["map", "noise model", "random"]
    drows = []
    for set_name, ids in [("all occluded thumbnails", vids)] + list(sets.items()):
        if not len(ids):
            continue
        D = np.stack([per[v]["drop"] for v in ids])               # thumbnails x 3 x 5 (log-odds)
        Dp = np.stack([per[v]["drop_p"] for v in ids])
        for k in range(KMAX):
            row = dict(set=set_name, n=len(ids), k=k + 1)
            for o, nm in enumerate(names):
                row[f"drop_{nm.replace(' ', '_')}"] = float(D[:, o, k].mean())
                row[f"drop_p_{nm.replace(' ', '_')}"] = float(Dp[:, o, k].mean())
            for o, nm in ((1, "noise_model"), (2, "random")):
                m_, l_, h_ = mean_ci(D[:, 0, k] - D[:, o, k])
                row.update({f"map_minus_{nm}": m_, f"map_minus_{nm}_low": l_, f"map_minus_{nm}_high": h_})
            drows.append(row)
    dele = pd.DataFrame(drows)
    allv = dele[dele.set == "all occluded thumbnails"]
    rho = pd.DataFrame([dict(set=nm, n=len(ids), median_rho_real_vs_noise_map=float(np.median(
        [per[v]["rho_noise"] for v in ids])), share_abs_rho_below_0_3=float(np.mean(
        [abs(per[v]["rho_noise"]) < 0.3 for v in ids]))) for nm, ids in [("all occluded thumbnails", vids)]
        + list(sets.items()) if len(ids)])

    # single squares: per set, average change per square (descriptive) and what one square does
    srows, cells = [], []
    for set_name, ids in sets.items():
        if not len(ids):
            continue
        dp = np.stack([single[v]["dp"] for v in ids])
        top1 = np.array([np.abs(single[v]["dp"]).max() for v in ids])
        srows.append(dict(set=set_name, n=len(ids), mean_abs_change_one_square=float(np.abs(dp).mean()),
                          mean_largest_one_square=float(top1.mean()),
                          share_largest_above_0_05=float((top1 > 0.05).mean()),
                          mean_p_top=float(np.mean([single[v]["p0"] for v in ids]))))
        A = dp.mean(0)
        for j, (t, b, l, r) in enumerate(sq):
            cells.append(dict(set=set_name, row=j // COLS, col=j % COLS, mean_change=A[j],
                              mean_abs_change=float(np.abs(dp[:, j]).mean())))
    summ, cells = pd.DataFrame(srows), pd.DataFrame(cells)
    pl = latest_planted(cfg)
    public = pl == "passed"
    lines = [f"refit difference to predictions.csv: {sc.refit_diff:.4f}",
             "sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()),
             f"one square ({COLS} x {ROWS} grid, about {224 / COLS:.0f} px of the 224 input, about "
             f"{320 / COLS:.0f} x {180 / ROWS:.0f} px of the thumbnail), score points:\n"
             + summ.round(4).to_string(index=False),
             "deletion steps, all occluded thumbnails (drop of the model's log-odds away from its call; "
             "each k its own result):\n" + allv[["k", "n", "drop_map", "drop_noise_model", "drop_random",
                                                "drop_p_map", "drop_p_random", "map_minus_random",
                                                "map_minus_random_low", "map_minus_noise_model",
                                                "map_minus_noise_model_low"]].round(4).to_string(index=False),
             "(k = 1: the map's square is by construction the strongest single square, so map > random is "
             "automatic there; k = 2..5 are not)",
             "model dependence (rank correlation of the real map with the noise model's map, per thumbnail):\n"
             + rho.round(4).to_string(index=False),
             f"planted test (newest run): {pl} (the validation: occlusion is reported only if it passed)",
             f"PUBLISHABLE: {'yes' if public else 'NO → everything stays local'}"]
    w.csv(dele.round(5), "occlusion_deletion_steps.csv", public=public)
    w.csv(summ.round(5), "occlusion_one_square.csv", public=public)
    w.csv(rho.round(5), "occlusion_model_dependence.csv", public=public)
    w.csv(cells.round(5), "occlusion_maps.csv", public=public)
    np.savez(w.path("occlusion_per_thumbnail.npz", public=False), video_id=np.array(vids, dtype=str),
             change_p=np.stack([single[v]["dp"] for v in vids]) if vids else np.zeros((0, len(sq))),
             p_top=np.array([single[v]["p0"] for v in vids]))
    deletion_figure(plt, w, dele, public)
    maps_figure(plt, w, cells, summ, public)
    lines += overlays(cfg, plt, w, sets, single, per, enc, lab, d, sq, lo)
    lines.append(f"occlusion done in {time.time() - t0:.0f} s")
    return lines


def deletion_figure(plt, w, dele, public):
    a = dele[dele.set == "all occluded thumbnails"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ks = a.k.to_numpy()
    for nm, col, mk, off in (("map", BLUE, "o", -0.12), ("noise_model", INK2, "s", 0), ("random", GREY, "^", 0.12)):
        ax.scatter(ks + off, a[f"drop_{nm}"], color=col, marker=mk, s=45, label=nm.replace("_", " ") + " order",
                   zorder=3)
    for k, r in zip(ks, a.itertuples()):
        ax.text(k, max(r.drop_map, r.drop_noise_model, r.drop_random) + 0.03,
                f"vs random {r.map_minus_random:+.2f}\n({r.map_minus_random_low:+.2f} to {r.map_minus_random_high:+.2f})",
                ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k = {k}\nsquares greyed" for k in ks], fontsize=8)
    ax.set_ylabel("drop of the model's log-odds\naway from its own call")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"each k is its own result · n = {int(a.n.iloc[0])} thumbnails · black bars never greyed",
                 loc="left", fontsize=8, fontweight="normal", color=INK2)
    fig.suptitle("Deletion steps: greying the map's k most important squares vs k random squares", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "occlusion_deletion_steps.png", public=public)


def maps_figure(plt, w, cells, summ, public):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ob", [ORANGE, "white", BLUE])
    names = list(summ.set)
    lim = max(1e-9, float(np.abs(cells.mean_change).max()))
    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    for ax, name in zip(axes.ravel(), names):
        A = cells[cells.set == name].sort_values(["row", "col"]).mean_change.to_numpy().reshape(ROWS, COLS)
        ax.imshow(A, cmap=cmap, vmin=-lim, vmax=lim, aspect=(126 / ROWS) / (224 / COLS))
        ax.set_xticks([])
        ax.set_yticks([])
        s = summ.set_index("set").loc[name]
        ax.set_title(f"{name} (n = {int(s.n)}) · one square moves the score by {s.mean_abs_change_one_square:.3f} "
                     f"on average", fontsize=8)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-lim, lim))
    fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02).set_label(
        "average score change when the square is greyed\nblue: score fell (square pushed towards top)", fontsize=8)
    fig.suptitle("Average occlusion maps (description only: objects sit in different places, so averages are "
                 "expected to be flat)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.005, f"picture only (black bars never greyed) · {COLS} x {ROWS} squares of about {224 / COLS:.0f} px"
             f" of the 224 input (about {320 / COLS:.0f} x {180 / ROWS:.0f} px of the 320 x 180 thumbnail) · no "
             "thumbnails shown", fontsize=7.5, color=INK2)
    w.png(fig, "occlusion_maps.png", public=public)


def overlays(cfg, plt, w, sets, single, per, enc, lab, d, sq, lo, per_set: int = 2) -> list:
    """LOCAL ONLY: random thumbnails (2 per confident set, seed 42) with their single-square map, and the deletion
    steps k = 0..5 of the first one."""
    from .config import abs_path
    rng = np.random.default_rng(cfg["seed"])
    pick = [(name, v) for name in MAIN_SETS if len(sets.get(name, []))
            for v in rng.choice(sets[name], size=min(per_set, len(sets[name])), replace=False)]
    if not pick:
        return ["overlays: no thumbnails"]
    hi = visible_rows(320, 180)[1]
    dd = d.set_index("video_id")
    fig, axes = plt.subplots(4, 2, figsize=(11, 12))
    for ax, (name, v) in zip(axes.ravel(), pick):
        pic = input_picture(enc, enc.load([abs_path(cfg, lab.thumb_path[v])]))[int(lo):int(hi)]
        ax.imshow(pic)
        draw_squares(ax, sq, single[v]["dp"], lo)
        k = int(np.argmax(np.abs(single[v]["dp"])))
        ax.set_title(f"{name} · {dd.alias[v]} · really {dd.label[v]} · score {single[v]['p0']:.2f}\n"
                     f"largest single square: {single[v]['p0']:.2f} → {single[v]['p0'] - single[v]['dp'][k]:.2f}",
                     fontsize=8.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle("LOCAL ONLY (thumbnails belong to their creators) · one square greyed at a time; blue = score fell "
                 f"(pushed towards top), orange = score rose · squares to scale, about {320 / COLS:.0f} x {180 / ROWS:.0f} px", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "occlusion_overlays_local.png", public=False)

    name, v = pick[0]                                            # deletion steps of one thumbnail
    x = enc.load([abs_path(cfg, lab.thumb_path[v])])
    order = np.argsort(-single[v]["ev"])
    fig, axes = plt.subplots(1, KMAX + 1, figsize=(16, 2.6))
    p_k = [single[v]["p0"]] + list(single[v]["p0"] - per[v]["call"] * per[v]["drop_p"][0])
    for k, ax in enumerate(axes):
        xk = enc.copy(x, 1)
        for j in order[:k]:
            fill(xk, 0, sq[j])
        ax.imshow(input_picture(enc, xk)[int(lo):int(hi)])
        ax.set_title(f"k = {k}: score {p_k[k]:.2f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"LOCAL ONLY · deletion steps of one thumbnail ({name}): the map's k most important squares greyed",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    w.png(fig, "occlusion_deletion_example_local.png", public=False)
    return [f"overlays: {len(pick)} thumbnails + deletion example (local only)"]


# ---------- clear occlusion figures from saved public tables (no new run) ---------------------------------
SHORT = {"confident-right top": "right, top", "confident-right bottom": "right, bottom",
         "confident-wrong top": "wrong, top", "confident-wrong bottom": "wrong, bottom", "comparison = yes": "comparison"}


def occlusion_figures(cfg, w: Writer, sources: list) -> list:
    """Three simple figures from the public tables of an occlusion run and its planted runs:
    1 where the effect sits (share of the total effect per square), 2 deletion steps in score points,
    3 planted test per grid. sources: viz folders (e.g. a3 a2 a1); every file is read, nothing is run."""
    plt = _plt()
    viz = cfg["out"] / "viz"
    found = lambda name: [viz / s / "public" / name for s in sources if (viz / s / "public" / name).exists()]  # noqa
    lines = []
    m, d = found("occlusion_maps.csv"), found("occlusion_deletion_steps.csv")
    if m:
        cells = pd.read_csv(m[0])
        names = list(dict.fromkeys(cells.set))
        rows, cols = int(cells.row.max()) + 1, int(cells.col.max()) + 1
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.0), gridspec_kw=dict(hspace=0.35))
        vmax = 0
        shares = {}
        for name in names:
            c = cells[cells.set == name].sort_values(["row", "col"])
            shares[name] = (c.mean_abs_change / c.mean_abs_change.sum()).to_numpy().reshape(rows, cols)
            vmax = max(vmax, shares[name].max())
        centre = [(r, k) for r in range(1, rows - 1) for k in range(cols // 3, cols - cols // 3)]
        for ax, name in zip(axes.ravel(), names):
            S = shares[name]
            ax.imshow(S, cmap="Blues", vmin=0, vmax=vmax, aspect=(126 / rows) / (224 / cols))
            cs = sum(S[r, k] for r, k in centre)
            r0, k0 = min(r for r, _ in centre), min(k for _, k in centre)
            nr, nk = len({r for r, _ in centre}), len({k for _, k in centre})
            ax.add_patch(__import__("matplotlib").patches.Rectangle((k0 - 0.5, r0 - 0.5), nk, nr, fill=False,
                                                                     ec=ORANGE, lw=2.2))   # the centre squares
            ax.set_title(f"{SHORT.get(name, name)} · centre {100 * cs:.0f}% (even: {100 * len(centre) / (rows * cols):.0f}%)",
                         fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(names):]:
            ax.axis("off")
        even = len(centre) / (rows * cols)
        fig.suptitle("Where the effect sits: darker = greying this square changes the score more", x=0.01,
                     ha="left", fontsize=11, fontweight="bold")
        fig.text(0.01, 0.01, f"orange frame = centre ({len(centre)} of {rows * cols} squares, so {100 * even:.0f}% of the "
                 "effect if every square mattered equally) · darker = larger share of the set's total effect · picture "
                 "only, no thumbnails", fontsize=8, color=INK2)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, hspace=0.35, wspace=0.05)
        w.png(fig, "occlusion_where.png", public=True)
        out = pd.DataFrame([dict(set=n, centre_share=sum(shares[n][r, k] for r, k in centre), even_share=even,
                                 left_third=shares[n][:, :cols // 3].sum(), right_third=shares[n][:, -(cols // 3):].sum())
                            for n in names]).round(4)
        w.csv(out, "occlusion_where.csv", public=True)
        lines.append("where:\n" + out.to_string(index=False))
    if d:
        a = pd.read_csv(d[0])
        a = a[a.set == "all occluded thumbnails"].sort_values("k")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for col, nm, colr, mk in (("drop_p_map", "most important squares (map)", BLUE, "o"),
                                  ("drop_p_noise_model", "noise model's squares", INK2, "s"),
                                  ("drop_p_random", "random squares", GREY, "^")):
            if col in a:
                ax.plot(a.k, 100 * a[col], color=colr, marker=mk, lw=1.8, label=nm)
                ax.text(a.k.iloc[-1] + 0.12, 100 * a[col].iloc[-1], f"{100 * a[col].iloc[-1]:.0f}", va="center",
                        fontsize=9, color=colr)
        ax.set_xticks(a.k)
        ax.set_xlim(0.7, a.k.max() + 0.6)
        ax.set_xlabel("number of squares covered together")
        ax.set_ylabel("points the score moved\n(score from 0 to 100)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        fig.suptitle(f"Covering the {int(a.k.max())} most important squares moves the score by "
                     f"{100 * a.drop_p_map.iloc[-1]:.0f} points; {int(a.k.max())} random squares: "
                     f"{100 * a.drop_p_random.iloc[-1]:.0f}", x=0.01, ha="left",
                     fontsize=11, fontweight="bold")
        ax.set_title(f"{int(a.n.iloc[0])} thumbnails · each number of squares is its own result · the first square is "
                     "the strongest single square by definition", loc="left", fontsize=8, fontweight="normal",
                     color=INK2)
        fig.tight_layout()
        w.png(fig, "occlusion_steps.png", public=True)
        lines.append("steps (score points): map " + ", ".join(f"{v:.2f}" for v in a.drop_p_map)
                     + " · random " + ", ".join(f"{v:.2f}" for v in a.drop_p_random))
    pl = [pd.read_csv(p) for p in found("planted_summary.csv")]
    pl = [t for t in pl if "grid" in t and "level" in t]                    # older planted tables are skipped
    pl = pd.concat(pl).dropna(subset=["grid"]).drop_duplicates("grid") if pl else pd.DataFrame()
    if len(pl):
        pl = pl.assign(cells=[int(g.split(" x ")[0]) * int(g.split(" x ")[1]) for g in pl.grid]).sort_values("cells")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        y = np.arange(len(pl))
        for i, r in enumerate(pl.itertuples()):
            ax.plot([r.top1_low95, r.top1_high95], [i, i], color=BLUE, lw=2)
            ax.scatter([r.top1_on_square], [i], color=BLUE, s=50, zorder=3)
            ax.scatter([r.chance_top1], [i], marker="|", color=INK2, s=200, zorder=3)
            ax.text(0.01, i - 0.3, f"{100 * r.top1_on_square:.0f} of 100 (likely between {100 * r.top1_low95:.0f} and "
                    f"{100 * r.top1_high95:.0f}; random guess {100 * r.chance_top1:.0f}) · {r.level}", ha="left",
                    va="center", fontsize=8.5)
        for x, t in ((pl.hint_level.iloc[0], "hint"), (pl.reliable_level.iloc[0], "reliable")):
            ax.axvline(x, color=GREY, ls="--", lw=1)
            ax.text(x, len(pl) - 0.45, t, ha="center", fontsize=8, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r.grid} squares\n(~{320 / int(r.grid.split(' x ')[0]):.0f} px of the thumbnail)"
                            for r in pl.itertuples()], fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.7, len(pl) - 0.2)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        ax.set_xticklabels(["0", "20", "40", "60", "80", "100"])
        ax.set_xlabel("out of 100 thumbnails with a pasted red square: how often the map points at it")
        ax.set_title("dot = result, bar = likely range (95%) · | = random guess", loc="left", fontsize=8,
                     fontweight="normal", color=INK2)
        fig.suptitle("Planted test: can occlusion find a square we pasted ourselves?", x=0.01, ha="left",
                     fontsize=11, fontweight="bold")
        fig.tight_layout()
        w.png(fig, "occlusion_planted.png", public=True)
        w.csv(pl.drop(columns="cells").round(4), "occlusion_planted.csv", public=True)
        lines.append("planted: " + "; ".join(f"{r.grid} {r.top1_on_square:.0%}" for r in pl.itertuples()))
    return lines or [f"nothing found in {sources}"]



# ---------- synthetic input → output example (public: drawn pictures, no real thumbnail) ------------------
def draw_examples(folder: Path) -> list:
    """Two drawn 320 x 180 pictures: A = two products side by side on a colourful background with 'VS';
    B = one product on a plain grey background. Synthetic, made here; no real thumbnail."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=40)
    a = Image.new("RGB", (320, 180))
    d = ImageDraw.Draw(a)
    for x in range(320):                                          # colourful left-to-right gradient
        t = x / 319
        d.line([(x, 0), (x, 179)], fill=(int(120 + 130 * t), int(40 + 60 * t), int(200 - 150 * t)))
    for x0, screen in ((40, (60, 200, 255)), (200, (255, 120, 80))):
        d.rounded_rectangle((x0, 25, x0 + 80, 160), 12, fill=(25, 25, 30))
        d.rounded_rectangle((x0 + 6, 33, x0 + 74, 152), 8, fill=screen)
    d.text((160, 92), "VS", font=font, fill=(255, 230, 0), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    b = Image.new("RGB", (320, 180), (150, 150, 150))
    d = ImageDraw.Draw(b)
    d.rounded_rectangle((120, 25, 200, 160), 12, fill=(25, 25, 30))
    d.rounded_rectangle((126, 33, 194, 152), 8, fill=(90, 90, 100))
    out = []
    for name, im in (("A: two products side by side, colourful", a), ("B: one product, plain grey background", b)):
        p = folder / f"synthetic_{name[0]}.png"
        im.save(p)
        out.append((name, p))
    return out


def synthetic(cfg, w: Writer) -> list:
    """Input → output on drawn pictures: the saved checker (trained on all top/bottom thumbnails, same settings as
    M6; an unknown channel is centred with the average over all channels) gives a score 0-100, the nearest visual
    group, and an occlusion map on the same squares as the occlusion check."""
    import joblib
    plt = _plt()
    path = cfg["models"] / "checker.joblib"
    if not path.exists():
        return [f"synthetic example skipped: no checker at {path}"]
    bnd = joblib.load(path)
    mean = bnd["overall_mean"]
    score = lambda F: bnd["model"].decision_function(np.asarray(F, "float64") - mean)   # noqa: E731
    enc = Encoder(cfg)
    sq = picture_squares()
    lo, hi = visible_rows(320, 180)
    rows, figs = [], []
    for name, p in draw_examples(w.dir):
        x = enc.load([p])
        F = enc.encode(x)
        L0 = float(score(F)[0])
        ev = square_map(enc.encode, enc.copy, x, sq, score)        # log-odds change per square
        p0 = float(sigmoid(L0))
        dp = p0 - sigmoid(L0 - ev)                                  # > 0: covering lowered the score
        g = (F[0] - mean) if bnd["group_centred"] else F[0]
        C = bnd["group_centres"]
        gi = int(np.argmax(C @ g / (np.linalg.norm(C, axis=1) * np.linalg.norm(g) + 1e-12)))
        k = int(np.argmax(np.abs(dp)))
        gid = bnd["group_ids"][gi]
        grp = group_labels(cfg).get(gid, f"g{gid}")               # current display names (as in the results)
        rows.append(dict(picture=name, score_0_100=round(100 * p0, 1), nearest_group=grp,
                         largest_square_change_points=round(100 * float(dp[k]), 1)))
        figs.append((name, x, dp, p0, grp, k))
    w.csv(pd.DataFrame(rows), "synthetic_example.csv", public=True)
    fig, axes = plt.subplots(len(figs), 2, figsize=(10, 2.9 * len(figs)))
    for (name, x, dp, p0, grp, k), (a1, a2) in zip(figs, np.atleast_2d(axes)):
        pic = input_picture(enc, x)[int(lo):int(hi)]
        a1.imshow(pic)
        a1.set_title(f"input · {name}", loc="left", fontsize=9)
        a2.imshow(pic)
        draw_squares(a2, sq, dp, lo)
        a2.set_title(f"output · score {100 * p0:.0f} of 100 · nearest group {grp}\n"
                     f"covering the strongest square: {100 * p0:.0f} → {100 * (p0 - dp[k]):.0f}", loc="left",
                     fontsize=9)
        for a in (a1, a2):
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("SYNTHETIC example (drawn pictures, not real thumbnails): input → model score → which part moved it",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.005, "score: the model trained on all top/bottom thumbnails of the run; 50 = no lean, "
             "above 50 = more like a channel's top thumbnails · blue square = covering it lowered the score, orange = "
             "raised it · an illustration of the steps, not a finding", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    w.png(fig, "synthetic_example.png", public=True)
    return ["synthetic example:\n" + pd.DataFrame(rows).to_string(index=False)]


TEST_PARTS = ("facts", "middle", "planted", "occlusion", "occlusion-figures", "synthetic")
PUBLISH_TESTS = {  # clear figures (from --part occlusion-figures) + the tables behind them
    "occlusion_where.png": "figures/occlusion_where.png", "occlusion_where.csv": "tables/occlusion_where.csv",
    "occlusion_steps.png": "figures/occlusion_steps.png",
    "occlusion_planted.png": "figures/occlusion_planted.png", "occlusion_planted.csv": "tables/occlusion_planted.csv",
    "occlusion_deletion_steps.csv": "tables/occlusion_deletion_steps.csv",
    "occlusion_one_square.csv": "tables/occlusion_one_square.csv",
    "occlusion_model_dependence.csv": "tables/occlusion_model_dependence.csv",
    "occlusion_maps.csv": "tables/occlusion_maps.csv",
    "synthetic_example.png": "figures/synthetic_example.png", "synthetic_example.csv": "tables/synthetic_example.csv"}


def set_grid(grid: str | None) -> None:
    """--occ-grid '14x8' (about 16 px squares) or '9x5' (about 25 px, the default)."""
    global COLS, ROWS
    if grid:
        COLS, ROWS = (int(v) for v in grid.lower().split("x"))


def run_tests(cfg, w: Writer, part: str, first_new: int, occ_group: int = 9, occ_n: int = 150,
              occ_grid: str | None = None, sources: list | None = None) -> Path:
    set_grid(occ_grid)
    if part == "facts":
        notes = facts(cfg, w)
    elif part == "middle":
        notes = middle_test(cfg, w, first_new)
    elif part == "planted":
        notes = planted(cfg, w)
    elif part == "occlusion-figures":
        notes = occlusion_figures(cfg, w, sources or [])
    elif part == "synthetic":
        notes = synthetic(cfg, w)
    else:
        notes = occlusion(cfg, w, first_new, group=occ_group, n=occ_n)
    notes += privacy_check(w, load_labeled(cfg))
    w.text("\n".join(notes) + "\n", f"notes_{part}.txt", public=False)
    print("\n".join(notes))
    print(f"\nnew files ({len(w.written)}):")
    for p in w.written:
        print(f"  {p.relative_to(cfg['base'])}")
    return w.dir
