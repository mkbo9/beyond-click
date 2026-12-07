"""Reporting views on a finished run. They add outputs only; they never change a setting or an M1-M4 file.

new_only(cfg, first_new)  M5 again, but only on the channels from alias ch<first_new> onward (aliases = order
                          of the channel list). Same code, same settings, same groups and elements; inputs are
                          filtered copies in "new-only" sub-folders (data/interim/<run>/new-only/,
                          data/processed/<run>/new-only/, outputs/<run>/new-only/). The models are not refitted:
                          M6 already scored every channel with a model that never saw it, so the new-only model
                          view is the per-channel AUCs of the new channels (predict_channels.csv, and
                          element_model_channels.csv if present): mean, 95% t-interval over channels.
element_model(cfg)        The element-only model of M6 (same code, same settings, own shuffled check) on the
                          elements the current compare.csv compares. Writes outputs/<run>/element_model.csv and
                          element_model_channels.csv. Used when M5 is re-run without re-running the slow
                          fingerprint models.
slices(cfg)               How the prediction model behaves on slices of the thumbnails (black box): for every
                          element (yes / no) and every group: mean p_top, AUC inside the slice, share of
                          confident errors. Plus every row's effect per channel (how much channels differ).
                          Writes outputs/<run>/slices/slices.csv, channel_effects.csv (+ .html charts if plotly
                          is installed) and data/processed/<run>/predictions_ranked.csv (per video, local only).

Confident error: inside its channel, a top thumbnail among the 20% lowest p_top, or a bottom thumbnail among
the 20% highest. With no signal about 20% of thumbnails are confident errors.
"""
import json
import shutil

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import m5_compare, m6_predict
from .m4_describe import group_labels
from .m7_show import aliases, _banner
from .store import load_labeled, merge_checked

CONFIDENT = 0.20          # lowest / highest 20% of p_top inside a channel
MIN_PER_CLASS = 3         # a channel counts for the slice AUC only with >= 3 top and >= 3 bottom thumbnails in it


# ---------- new-only view -------------------------------------------------------------------------------
def view_cfg(cfg: dict, name: str) -> dict:
    """A copy of cfg whose run folders get a sub-folder `name` (thumbnails and logs stay shared)."""
    v = dict(cfg)
    for key in ("interim", "processed", "out"):
        v[key] = cfg[key] / name
        v[key].mkdir(parents=True, exist_ok=True)
    return v


def alias_table(cfg: dict, handles) -> dict:
    """handle → alias number (1 = ch01). A real run stops if a handle is not in the channel list."""
    handles = sorted(set(handles))
    if cfg["mode"] != "fake":
        known = {str(h).lower() for h in cfg.get("channels") or []}
        unknown = [h for h in handles if h.lower() not in known]
        if unknown:
            raise SystemExit(f"{len(unknown)} channel(s) in labeled.csv are not in the channel list: aliases unsafe.")
    return {h: int(a[2:]) for h, a in aliases(cfg, handles).items()}


def new_only(cfg: dict, first_new: int = 14) -> dict:
    """M5 on the channels with alias >= first_new + model view from per-channel AUCs. Returns the view's cfg."""
    df = load_labeled(cfg)
    num = alias_table(cfg, df.channel_handle)
    keep = df[df.channel_handle.map(num) >= first_new]
    n_ch = keep.channel_handle.nunique()
    if n_ch < 2:
        raise SystemExit(f"new-only view: {n_ch} channel(s) from ch{first_new:02d} on; need at least 2.")
    v = view_cfg(cfg, "new-only")
    keep.to_csv(v["interim"] / "labeled.csv", index=False)                       # filtered video list
    for name in ("groups.csv", "elements.csv"):                                  # filtered per-video tables
        merge_checked(keep[["video_id"]], cfg, name, "m3/m4").to_csv(v["processed"] / name, index=False)
    for name in ("group_names.csv", "element_cuts.json", "grouping.json"):       # same groups, same element status
        if (cfg["processed"] / name).exists():
            shutil.copy2(cfg["processed"] / name, v["processed"] / name)
    (v["out"] / "view.json").write_text(json.dumps(dict(
        view="new-only", first_alias=f"ch{first_new:02d}", channels=int(n_ch), thumbnails=int(len(keep)),
        note="M5 with unchanged code and settings on these channels only; groups and elements from the full run; "
             "model scores = per-channel AUCs of these channels from the full run (no refit)"), indent=1))
    print(f"new-only view: {n_ch} channels from ch{first_new:02d} on, {len(keep)} thumbnails → {v['out']}")
    print("\n== M5 Compare (new-only) ==")
    m5_compare.run(v)
    print("\n== Models on the new channels (per-channel AUCs, no refit) ==")
    model_view(cfg, set(keep.channel_handle), v["out"] / "model_new_channels.csv")
    return v


def model_view(cfg: dict, handles: set, path) -> pd.DataFrame:
    """Per model: mean of the per-channel AUCs of `handles`, 95% t-interval over those channels, channels > 0.5."""
    frames = [pd.read_csv(cfg["out"] / f) for f in ("predict_channels.csv", "element_model_channels.csv")
              if (cfg["out"] / f).exists()]
    if not frames:
        raise SystemExit("No predict_channels.csv: run M6 first.")
    pc = pd.concat(frames, ignore_index=True)
    pc = pc[pc.channel_handle.isin(handles)]
    rows = []
    for model, g in pc.groupby("model", sort=False):
        a = g.auc.to_numpy()
        half = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.nan
        rows.append(dict(model=model, channels=len(a), auc=round(a.mean(), 4), ci_low=round(a.mean() - half, 4),
                         ci_high=round(a.mean() + half, 4), channels_above_half=int((a > 0.5).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    return out


def element_model(cfg: dict) -> pd.DataFrame:
    """M6's element-only model with M6's own functions, on the elements the current compare.csv compares."""
    df = load_labeled(cfg)
    el = merge_checked(df[["video_id"]], cfg, "elements.csv", "m4")
    keep = df.label.isin(["top", "bottom"]).to_numpy()
    d = df[keep].reset_index(drop=True)
    y = (d.label == "top").astype(int).to_numpy()
    ch = d.channel_handle.to_numpy()
    used = m6_predict.compared_elements(cfg)
    X = el[[f"p_{e}" for e in used]].to_numpy()[keep]
    n = int(cfg.get("model_shuffles", 100))
    p = m6_predict.predict_unseen_channels(X, y, ch)
    s = m6_predict.scores(y, p, ch)
    sh = m6_predict.shuffled_check(X, y, ch, np.random.default_rng(cfg["seed"]), n)
    name = "element-only model"
    row = dict(model=name, features=", ".join(used), **s, shuffled_mean=sh.mean(),
               shuffled_low=np.quantile(sh, 0.025), shuffled_high=np.quantile(sh, 0.975),
               p=(1 + (sh >= s["auc"] - 1e-12).sum()) / (1 + n), n_shuffles=n)
    out = pd.DataFrame([row]).round(4)
    out.to_csv(cfg["out"] / "element_model.csv", index=False)
    pd.DataFrame([dict(model=name + " (current list)", channel_handle=c, auc=round(a, 4),
                       n_top=int(y[ch == c].sum()), n_bottom=int((1 - y[ch == c]).sum()))
                  for c, a in m6_predict.channel_aucs(y, p, ch).items()]).to_csv(
        cfg["out"] / "element_model_channels.csv", index=False)
    print(f"  element-only model ({len(used)} elements): AUC {s['auc']:.3f} · shuffled {sh.mean():.3f} "
          f"(95% of shuffles {row['shuffled_low']:.3f}–{row['shuffled_high']:.3f}) · p = {row['p']:.3f}")
    return out


# ---------- Phase I slices ------------------------------------------------------------------------------
def ranked_predictions(cfg: dict) -> pd.DataFrame:
    """predictions.csv + channel alias + rank of p_top inside the channel (0 = lowest) + confident error."""
    pred = pd.read_csv(cfg["processed"] / "predictions.csv")
    lab = load_labeled(cfg).set_index("video_id")
    d = pred.merge(lab[["channel_handle"]], left_on="video_id", right_index=True, how="left", validate="one_to_one")
    num = alias_table(cfg, d.channel_handle)
    d["alias"] = d.channel_handle.map(lambda h: f"ch{num[h]:02d}")
    d["rank"] = d.groupby("channel_handle").p_top.rank(pct=True, method="average")
    d["confident_error"] = (((d.label == "top") & (d["rank"] <= CONFIDENT))
                            | ((d.label == "bottom") & (d["rank"] > 1 - CONFIDENT)))
    return d


def _slice_row(s: pd.DataFrame) -> dict:
    y = (s.label == "top").astype(int).to_numpy()
    aucs = [roc_auc_score(g.label == "top", g.p_top) for _, g in s.groupby("channel_handle")
            if (g.label == "top").sum() >= MIN_PER_CLASS and (g.label == "bottom").sum() >= MIN_PER_CLASS]
    return dict(n=len(s), n_top=int(y.sum()), n_bottom=int(len(y) - y.sum()),
                share_top=round(y.mean(), 4) if len(y) else np.nan,
                mean_p_top=round(s.p_top.mean(), 4), mean_p_top_top=round(s.p_top[y == 1].mean(), 4),
                mean_p_top_bottom=round(s.p_top[y == 0].mean(), 4),
                auc_pooled=round(roc_auc_score(y, s.p_top), 4) if 0 < y.sum() < len(y) else np.nan,
                auc_channels=round(float(np.mean(aucs)), 4) if aucs else np.nan, n_channels_auc=len(aucs),
                confident_error_share=round(s.confident_error.mean(), 4))


def per_channel_effects(d: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """Per channel and row: share among top − share among bottom (the numbers M5 averages)."""
    rows = []
    for (h, a), g in d.groupby(["channel_handle", "alias"]):
        top, bot = g.label == "top", g.label == "bottom"
        if top.sum() == 0 or bot.sum() == 0:
            continue
        for col in F.columns:
            f = F.loc[g.index, col]
            rows.append(dict(alias=a, row=col, effect=round(f[top].mean() - f[bot].mean(), 4),
                             n_top=int(top.sum()), n_bottom=int(bot.sum())))
    return pd.DataFrame(rows)


def slices(cfg: dict, first_new: int = 14) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = ranked_predictions(cfg)
    d = merge_checked(d, cfg, "elements.csv", "m4")
    d = merge_checked(d, cfg, "groups.csv", "m3")
    names = group_labels(cfg)
    comp = pd.read_csv(cfg["out"] / "compare.csv").set_index("name")
    verdict = comp.verdict.to_dict()

    rows = [dict(kind="all", name="all thumbnails", slice="all", **_slice_row(d))]
    F = {}
    for e in cfg["elements"]:
        has = d[f"has_{e}"].astype(bool)
        F[e] = has.astype(float)
        for val, m in (("yes", has), ("no", ~has)):
            if m.any():
                rows.append(dict(kind="element", name=e, slice=val, m5_verdict=verdict.get(e, ""), **_slice_row(d[m])))
    for g, label in names.items():
        m = d.group == g
        F[label] = m.astype(float)
        if m.any():
            rows.append(dict(kind="group", name=label, slice="in group", m5_verdict=verdict.get(label, ""),
                             **_slice_row(d[m])))
    if (d.group == -1).any():
        rows.append(dict(kind="group", name="ungrouped", slice="in group", **_slice_row(d[d.group == -1])))
    sl = pd.DataFrame(rows)

    eff = per_channel_effects(d, pd.DataFrame(F, index=d.index))
    eff["channels_from"] = np.where(eff.alias.str[2:].astype(int) >= first_new, "new", "old")
    eff = eff.merge(comp[["kind", "effect", "verdict"]].rename(columns=dict(effect="m5_effect", verdict="m5_verdict")),
                    left_on="row", right_index=True, how="left")

    out = cfg["out"] / "slices"
    out.mkdir(parents=True, exist_ok=True)
    sl.to_csv(out / "slices.csv", index=False)
    eff.to_csv(out / "channel_effects.csv", index=False)
    d[["video_id", "alias", "label", "p_top", "rank", "confident_error"]].to_csv(
        cfg["processed"] / "predictions_ranked.csv", index=False)       # per video: local only (never public)
    print(f"slices: {len(sl)} rows → {out / 'slices.csv'} · channel effects: {len(eff)} rows → channel_effects.csv")
    _charts(cfg, sl, eff, comp, out)
    return sl, eff


def _charts(cfg, sl, eff, comp, out) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  plotly not installed: slice charts skipped")
        return
    banner = _banner(cfg)
    head = f"<p style='background:#fde68a;padding:8px'><b>{banner}</b></p>" if banner else ""

    # 1) AUC inside each slice (averaged over channels), yes vs no per element, plus each group
    base = sl[sl.kind == "all"].iloc[0]
    rows = sl[sl.kind != "all"].copy()
    rows["label"] = np.where(rows.kind == "element", rows.name + " = " + rows.slice, rows.name)
    rows = rows.iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=rows.auc_channels, y=rows.label, mode="markers",
        marker=dict(size=9, color=np.where(rows.slice == "no", "#ea580c", "#2563eb"),
                    symbol=np.where(rows.slice == "no", "circle-open", "circle")),
        customdata=np.c_[rows.n, rows.n_channels_auc, rows.mean_p_top, rows.confident_error_share],
        hovertemplate="%{y}<br>AUC %{x:.3f}<br>n %{customdata[0]} · channels %{customdata[1]}"
                      "<br>mean p_top %{customdata[2]:.3f}<br>confident errors %{customdata[3]:.1%}<extra></extra>"))
    fig.add_vline(x=0.5, line_dash="dot", annotation_text="coin flip")
    fig.add_vline(x=base.auc_channels, line_dash="dash", annotation_text="all thumbnails")
    fig.update_layout(height=26 * len(rows) + 160, xaxis_title="AUC inside the slice (average over channels)",
                      margin=dict(l=260))
    (out / "slices.html").write_text(
        f"<html><head><meta charset='utf-8'></head><body style='font-family:sans-serif'>{head}"
        "<h1>Model behaviour by slice</h1><p>Filled = element present / group members; open = element absent. "
        "Hover: size, mean p_top, share of confident errors (about 20% = no signal).</p>"
        + fig.to_html(full_html=False, include_plotlyjs="cdn") + "</body></html>", encoding="utf-8")

    # 2) per-channel effects of the compared rows (dots = channels), M5 average as a bar mark
    shown = comp[~comp.verdict.isin(["uninformative", "unreliable"])]
    e = eff[eff.row.isin(shown.index)]
    fig2 = go.Figure()
    for grp, colour, sym in (("old", "#9ca3af", "circle-open"), ("new", "#2563eb", "circle")):
        s = e[e.channels_from == grp]
        fig2.add_trace(go.Scatter(x=s.effect * 100, y=s.row, mode="markers", name=f"{grp} channels",
                                  marker=dict(color=colour, symbol=sym, size=7), text=s.alias,
                                  hovertemplate="%{text}: %{x:.1f} pts<extra></extra>"))
    fig2.add_trace(go.Scatter(x=shown.effect * 100, y=shown.index, mode="markers", name="average (M5)",
                              marker=dict(color="black", symbol="line-ns-open", size=18, line=dict(width=3))))
    fig2.add_vline(x=0, line_dash="dot")
    fig2.update_layout(height=30 * len(shown) + 180, xaxis_title="share among top − share among bottom (points)",
                       margin=dict(l=260))
    (out / "channel_effects.html").write_text(
        f"<html><head><meta charset='utf-8'></head><body style='font-family:sans-serif'>{head}"
        "<h1>Per-channel effects (how much channels differ)</h1><p>One dot per channel and row; black mark = the "
        "average M5 reports.</p>" + fig2.to_html(full_html=False, include_plotlyjs="cdn") + "</body></html>",
        encoding="utf-8")
    print(f"  charts: {out / 'slices.html'}, {out / 'channel_effects.html'}")
