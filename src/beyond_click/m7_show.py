"""M7 Show: map, comparison chart, model chart (Plotly HTML) + galleries + summary.

Writes (docs/INTERFACES.md): outputs/map.html, compare.html, model.html (need plotly),
                             outputs/gallery.html, elements.html, summary.md (no plotly needed)
Also provides check_pages() for M4: check_groups.html, check_elements.html with top/bottom hidden.
"""
import html
import json
import os
import pandas as pd

from .config import abs_path
from .m4_describe import group_labels, load_cuts
from .store import load_labeled, merge_checked

BLUE, ORANGE, GRAY = "#2563eb", "#ea580c", "#9ca3af"
BORDER = {"top": BLUE, "bottom": ORANGE}


def _load(cfg):
    d = merge_checked(load_labeled(cfg), cfg, "groups.csv", "m3")
    d["group_name"] = d.group.map(group_labels(cfg)).fillna("ungrouped")
    return d


def _banner(cfg) -> str:
    """FAKE in fake mode; otherwise the run note from config.yaml (e.g. EXPLORATORY), shown on every page."""
    note = str(cfg.get("run_note") or "")
    if cfg["mode"] == "fake":
        return "FAKE DATA: test run, not real results" + (f" · {note}" if note else "")
    return note


# Verdict → colour + marker shape + text, so the chart never relies on colour alone (colour-blind safe)
VERDICT_STYLE = {
    "more in top":    (BLUE, "triangle-right"),
    "more in bottom": (ORANGE, "triangle-left"),
    "unclear":        ("#4b5563", "circle"),
    "uninformative":  (GRAY, "circle-open"),
    "unreliable":     (GRAY, "x-open"),
}
# Text shown on the charts for each verdict (compare.csv keeps the original verdict values)
VERDICT_TEXT = {
    "more in top": "more in top",
    "more in bottom": "more in bottom",
    "unclear": "not proven (bar crosses 0)",
    "uninformative": "not tested: too rare / too common",
    "unreliable": "not tested: element unreliable",
}


def _chart_page(cfg, filename, title, intro, fig, side="", post_script=None):
    """Plotly chart(s) inside a small HTML page: FAKE banner, title, short explanation, optional side panel.

    fig = one figure, or a list of (heading, text, figure) shown one below the other.
    """
    parts = fig if isinstance(fig, list) else [("", "", fig)]
    divs = []
    for i, (head, text, f) in enumerate(parts):
        div = f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False,  # cdn: page loads plotly.js online
                        div_id="chart" if i == 0 else f"chart{i}",
                        post_script=post_script if i == 0 else None, config={"displaylogo": False})
        divs.append((f"<h2>{html.escape(head)}</h2>" if head else "") + text + div)
    div = "".join(divs)
    banner = f"<p style='background:#fde68a;padding:8px'><b>{_banner(cfg)}</b></p>" if _banner(cfg) else ""
    body = (f"<div style='display:flex;gap:16px;align-items:flex-start'><div style='flex:1;min-width:0'>{div}</div>{side}</div>"
            if side else div)
    (cfg["out"] / filename).write_text(
        f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
        f"<body style='font-family:sans-serif;margin:16px'>{banner}<h1>{html.escape(title)}</h1>{intro}{body}</body></html>",
        encoding="utf-8")


def aliases(cfg, handles) -> dict:
    """Channel handle → ch01, ch02, … (order of the channel list; unknown handles get the next numbers)."""
    order = [str(h).lower() for h in cfg.get("channels") or []]
    hs = sorted(set(handles), key=lambda h: (order.index(h.lower()) if h.lower() in order else len(order), h))
    return {h: f"ch{i + 1:02d}" for i, h in enumerate(hs)}


def map_chart(cfg, d):
    """Map: close points = thumbnails that look alike. Colour by top/bottom, by group or by channel (buttons).

    Hover/click shows the image. Display only: the statistics use the groups, not this map.
    """
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    palette = qualitative.Dark24 + qualitative.Light24                   # enough distinct colours for groups/channels
    alias = aliases(cfg, d.channel_handle.unique())
    hover = ("<b>%{customdata[1]}</b><br>%{customdata[2]} (%{customdata[6]})<br>%{customdata[3]}"
             "<br>ratio %{customdata[4]} · %{customdata[5]}<extra></extra>")

    def points(s):
        src = [os.path.relpath(abs_path(cfg, p), cfg["out"]) for p in s.thumb_path]   # image path seen from outputs/
        return list(zip(src, s.title.astype(str), s.channel.astype(str), s.group_name.astype(str),
                        s.ratio.round(2), s.label, s.channel_handle.map(alias)))

    # shape = top / bottom / middle (always); colour = group (default) or channel (button)
    shape = {"top": ("cross", 11, 1, 1.0), "bottom": ("line-ew-open", 12, 3, 1.0), "middle": ("circle", 5, 0, 0.35)}
    d = d.assign(_order=d.label.map({"middle": 0, "bottom": 1, "top": 2}))     # top/bottom drawn above middle
    fig, modes = go.Figure(), []                                         # modes[i] = colour mode of trace i
    for lab, text in (("top", "+ top"), ("bottom", "− bottom"), ("middle", "· middle")):
        sym, size, width, _ = shape[lab]                                 # legend-only entries explaining the shapes
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=text, legendgroup="shapes",
                                 marker=dict(color="#111827", symbol=sym, size=size,
                                             line=dict(width=width, color="#111827"))))
        modes.append("always")
    by_group = [(n, d[d.group_name == n]) for n in sorted(d.group_name.unique(), key=lambda n: (n == "ungrouped",
                int(n.split(":")[0][1:]) if n.startswith("g") and ":" in n else 0, n))]
    by_channel = [(a, d[d.channel_handle == h]) for h, a in sorted(alias.items(), key=lambda x: x[1])]
    for mode, sets in (("group", by_group), ("channel", by_channel)):
        for i, (name, s) in enumerate(sets):
            s = s.sort_values("_order", kind="stable")
            col = GRAY if name == "ungrouped" else palette[i % len(palette)]
            fig.add_trace(go.Scatter(
                x=s.map_x, y=s.map_y, mode="markers", name=name, visible=(mode == "group"),
                customdata=points(s), hovertemplate=hover,
                marker=dict(color=col, symbol=[shape[x][0] for x in s.label], size=[shape[x][1] for x in s.label],
                            opacity=[shape[x][3] for x in s.label],
                            line=dict(color=col, width=[shape[x][2] for x in s.label]))))
            modes.append(mode)
    buttons = [dict(label=text, method="update", args=[{"visible": [m in (mode, "always") for m in modes]}])
               for mode, text in (("group", "colour = group"), ("channel", "colour = channel"))]
    fig.update_layout(template="simple_white", height=750, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.02, x=0, yanchor="top"), hovermode="closest",  # below: clear of the toolbar
                      updatemenus=[dict(type="buttons", direction="right", x=0, y=1.08, xanchor="left",
                                        yanchor="bottom", buttons=buttons, showactive=True)],
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    side = ("<div id='panel' style='width:340px;position:sticky;top:10px;border:1px solid #ddd;padding:10px'>"
            "<img id='p_img' style='width:320px;display:none'>"
            "<p id='p_title' style='font-weight:bold'>Hover over or click a point to see its thumbnail.</p>"
            "<p id='p_info' style='font-size:14px'></p></div>")
    # small script: on hover/click copy the point's data into the side panel (textContent = no HTML injection)
    js = """
var gd = document.getElementById('{plot_id}');
function show(ev) {
  var c = ev.points[0].customdata; if (!c) return;
  var img = document.getElementById('p_img'); img.src = c[0]; img.style.display = 'block';
  document.getElementById('p_title').textContent = c[1];
  document.getElementById('p_info').textContent = c[2] + ' \\u00b7 ' + c[3] + ' \\u00b7 ratio ' + c[4] + ' \\u00b7 ' + c[5];
}
gd.on('plotly_hover', show); gd.on('plotly_click', show);
"""
    intro = ("<p>Each point is one thumbnail. Every thumbnail is described by 512 numbers (its CLIP fingerprint); "
             "UMAP squeezes them onto this flat map so that thumbnails that look alike land close together. "
             "Browsing only: the statistics use the groups and the model, not this map.</p>"
             "<p><b>Shape = result</b>: + top, − bottom, small faint dot = middle. <b>Colour = group</b> (the "
             f"{d.loc[d.group >= 0, 'group'].nunique()} groups used in the comparison) or, with the button, "
             "<b>colour = channel</b> (tight single-colour islands = one channel's house style). If one look went with "
             "top videos, one colour would carry mostly + and another mostly −. Click a legend entry to hide it, "
             "double-click it to show only that one. Ratio = views ÷ the channel's usual views. "
             "Scroll to zoom, double-click the map to reset.</p>")
    _chart_page(cfg, "map.html", "Map of all thumbnails", intro, fig, side=side, post_script=js)


def _compare_fig(c):
    """Rows of one kind (groups OR elements): effect with 95% interval; colour, shape AND text show the verdict."""
    import plotly.graph_objects as go
    c = c.sort_values("effect", ascending=False).reset_index(drop=True)    # largest "more in top" at the top
    c["row"] = c.name.astype(str)
    order = list(c.row[::-1])                                  # plotly draws the first category at the bottom
    fig = go.Figure()
    for verdict, (col, sym) in VERDICT_STYLE.items():
        s = c[c.verdict == verdict]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s.effect * 100, y=s.row, mode="markers", name=VERDICT_TEXT.get(verdict, verdict),
            marker=dict(color=col, symbol=sym, size=12, line=dict(width=2, color=col)),
            error_x=dict(type="data", symmetric=False, array=(s.ci_high - s.effect) * 100,
                         arrayminus=(s.effect - s.ci_low) * 100, color=col, thickness=2),
            customdata=list(zip(s.verdict, s.n_thumbnails, s.channels_positive, s.channels,
                                s.ci_low * 100, s.ci_high * 100, s.q.fillna(-1), s.largest_channel_share * 100)),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>difference %{x:+.1f} pts "
                          "(95%: %{customdata[4]:+.1f} to %{customdata[5]:+.1f})"
                          "<br>%{customdata[1]} top/bottom thumbnails · largest channel %{customdata[7]:.0f}%"
                          "<br>%{customdata[2]} of %{customdata[3]} channels positive"
                          "<br>q = %{customdata[6]:.3f} (−1 = not tested)<extra></extra>"))
    for r in c.itertuples():                                   # verdict as text at the right edge of every row
        fig.add_annotation(x=1.01, y=r.row, xref="paper", yref="y", text=VERDICT_TEXT.get(r.verdict, r.verdict),
                           showarrow=False,
                           xanchor="left", font=dict(color=VERDICT_STYLE.get(r.verdict, ("#4b5563",))[0], size=13))
    fig.add_vline(x=0, line_color="#6b7280", line_width=1)
    fig.update_layout(template="simple_white", height=170 + 34 * len(c), margin=dict(l=10, r=240, t=20, b=60),
                      xaxis_title="← more in bottom      difference in share, top − bottom (%-points)      more in top →",
                      yaxis=dict(categoryorder="array", categoryarray=order, title=None),
                      legend=dict(orientation="h", y=-0.15 if len(c) > 6 else -0.45), hovermode="closest")
    return fig


def compare_chart(cfg, comp):
    """Two separate charts: groups (what is shown, mostly product type) and elements (design choices)."""
    parts = []
    for kind, head, text in (
            ("group", "Groups: what the thumbnail shows (found by clustering; mostly product type or one channel's style)",
             "<p>A group \"more in top\" may reflect the <i>topic</i> of the videos, not the design.</p>"),
            ("element", "Elements: design choices (face, text, colours …)",
             "<p>Elements can appear on any topic, so they are the test of <i>design</i>.</p>")):
        c = comp[comp.kind == kind]
        if len(c):
            parts.append((head, text, _compare_fig(c)))
    intro = ("<p>For each row: how much more often it appears in a channel's top thumbnails than in its bottom ones "
             "(%-points, averaged over channels). Bar = 95% interval over channels. "
             "<i>more in top / more in bottom</i> only if the shuffle test passes the false-discovery correction "
             "and the interval excludes 0. <b>Not proven</b> = the bar crosses 0: with this many channels we cannot "
             "tell the direction; it does <i>not</i> mean \"no difference\". <b>Not tested: too rare / too common</b> = "
             "in fewer than 5% or more than 95% of the compared thumbnails; <b>not tested: element unreliable</b> = "
             "element scores disagree with the hand marks. Association only: topic, title and "
             "timing also affect views.</p>")
    _chart_page(cfg, "compare.html", "Top vs bottom thumbnails (within channels)", intro, parts)


def model_chart(cfg, pred, d=None):
    """AUC per model (average over test channels) next to that model's own shuffled-labels check."""
    import plotly.graph_objects as go
    p = pred.iloc[::-1].reset_index(drop=True)                # first model at the top
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=p.auc, y=p.model, orientation="h", marker=dict(color=BLUE), name="model",
        text=[f"{a:.2f} · p = {q:.3f}" for a, q in zip(p.auc, p.p)],
        textposition="inside", insidetextanchor="start", textfont=dict(color="white", size=14),
        error_x=dict(type="data", symmetric=False, array=p.auc_max_channel - p.auc,
                     arrayminus=p.auc - p.auc_min_channel, color="#374151", thickness=1.5),
        customdata=list(zip(p.auc_pooled, p.auc_min_channel, p.auc_max_channel, p.p, p.n_shuffles)),
        hovertemplate="<b>%{y}</b><br>average per channel %{x:.3f}<br>pooled %{customdata[0]:.3f}"
                      "<br>whisker: worst channel %{customdata[1]:.3f} – best channel %{customdata[2]:.3f}"
                      "<br>p = %{customdata[3]:.3f} (%{customdata[4]} shuffles)<extra></extra>"))
    # each model's own noise check: mean (diamond) and middle 95% (bar) of its shuffled-label runs
    fig.add_trace(go.Scatter(
        x=p.shuffled_mean, y=p.model, mode="markers", name="same model, shuffled labels",
        marker=dict(symbol="diamond", size=11, color=GRAY, line=dict(width=1, color="#374151")),
        error_x=dict(type="data", symmetric=False, array=p.shuffled_high - p.shuffled_mean,
                     arrayminus=p.shuffled_mean - p.shuffled_low, color=GRAY, thickness=6, width=0),
        hovertemplate="<b>%{y}</b><br>shuffled labels: mean %{x:.3f}<extra></extra>"))
    fig.add_shape(type="line", x0=0.5, x1=0.5, xref="x", y0=0, y1=1, yref="paper", layer="above",
                  line=dict(color="#111827", width=2, dash="dash"))
    fig.add_annotation(x=0.5, y=1, xref="x", yref="paper", yanchor="bottom", xanchor="right", showarrow=False,
                       text="0.5 = coin flip ")
    fig.update_layout(template="simple_white", height=160 + 80 * len(p), margin=dict(l=10, r=30, t=40, b=80),
                      xaxis=dict(range=[0, 1.05], title="AUC (average over test channels; 1 = perfect, 0.5 = coin flip)"),
                      yaxis=dict(title=None), legend=dict(orientation="h", y=-0.25), barmode="overlay")
    n = int(p.n_shuffles.max()) if len(p) else 0
    intro = ("<p>Each model is tested on channels it never saw in training. AUC = how often the model ranks a "
             "channel's top thumbnail above one of its bottom thumbnails (0.5 = coin flip, 1 = always right). "
             "Bar = AUC averaged over the test channels. <b>Whisker = worst to best single channel</b> (how much "
             "channels differ), not an error bar.</p>"
             f"<p>Gray diamond + band = <b>the same model's own sanity check</b>: retrained on top/bottom labels "
             f"shuffled at random inside each channel, {n} times (diamond = mean, band = middle 95%). "
             "p = share of shuffled runs that scored at least as high as the real model. "
             "A bar that ends right of its band found a pattern; inside the band = no better than chance.</p>")
    parts = [("Average over channels, all models", "", fig)]
    per_channel = _channel_auc_fig(cfg, d) if d is not None else None
    if per_channel is not None:
        parts.append(("AUC per channel, every model",
                      "<p>One dot per channel and model (outputs/predict_channels.csv), from models that never saw "
                      "the channel. Channels sorted by the fingerprint model.</p>", per_channel))
    _chart_page(cfg, "model.html", "Model test on unseen channels", intro, parts)


def _channel_auc_fig(cfg, d):
    """Dot per channel and model: AUC on that channel (from predict_channels.csv)."""
    import plotly.graph_objects as go
    path = cfg["out"] / "predict_channels.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path)
    if t.empty:
        return None
    alias = aliases(cfg, d.channel_handle.unique())
    t["ch"] = t.channel_handle.map(alias)
    first = t.model.iloc[0]
    order = list(t[t.model == first].sort_values("auc").ch)
    fig = go.Figure()
    for (model, s), (col, sym) in zip(t.groupby("model", sort=False),
                                      [(BLUE, "circle"), (ORANGE, "diamond"), ("#6b7280", "x")]):
        fig.add_trace(go.Scatter(
            x=s.auc, y=s.ch, mode="markers", name=model, marker=dict(color=col, symbol=sym, size=11),
            customdata=list(zip(s.n_top, s.n_bottom)),
            hovertemplate=f"<b>%{{y}}</b> · {model}: AUC %{{x:.3f}}<br>%{{customdata[0]}} top × "
                          "%{customdata[1]} bottom<extra></extra>"))
    fig.add_shape(type="line", x0=0.5, x1=0.5, xref="x", y0=0, y1=1, yref="paper",
                  line=dict(color="#111827", width=2, dash="dash"))
    fig.update_layout(template="simple_white", height=160 + 26 * len(order), margin=dict(l=10, r=30, t=30, b=80),
                      xaxis=dict(range=[0, 1.05], title="AUC on this channel (0.5 = coin flip)"),
                      yaxis=dict(categoryorder="array", categoryarray=order, title=None),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def charts(cfg, d, comp, pred):
    map_chart(cfg, d)
    compare_chart(cfg, comp)
    if len(pred):
        model_chart(cfg, pred, d)
    print("  charts: outputs/map.html, compare.html" + (", model.html" if len(pred) else ""))


def _img(cfg, r, blind=False, caption=None) -> str:
    src = os.path.relpath(abs_path(cfg, r.thumb_path), cfg["out"])   # link from outputs/ to the image
    colour = "#ddd" if blind else BORDER.get(r.label, "#ddd")        # blind pages never reveal top/bottom
    img = (f"<img src='{src}' width='192' style='border:4px solid {colour};margin:3px' "
           f"title='{html.escape(str(r.title))}'>")
    if caption is None:
        return img
    # small text under the image (e.g. the element score); never top/bottom
    return (f"<figure style='display:inline-block;margin:0 2px;text-align:center'>{img}"
            f"<figcaption style='font-size:12px'>{html.escape(caption)}</figcaption></figure>")


def _page(cfg, title, body, blind=False) -> str:
    banner = f"<p style='background:#fde68a;padding:8px'><b>{_banner(cfg)}</b></p>" if _banner(cfg) else ""
    legend = ("<p>Check page: top/bottom labels are hidden on purpose.</p>" if blind else
              "<p>Frame colour: <b style='color:#2563eb'>blue = top</b>, <b style='color:#ea580c'>orange = bottom</b>, gray = middle</p>")
    return f"<html><head><meta charset='utf-8'></head><body style='font-family:sans-serif'>{banner}<h1>{title}</h1>{legend}{body}</body></html>"


def gallery(cfg, d, n=12, blind=False, filename="gallery.html"):
    """Per group: the most typical thumbnails. Use it to check and fix the group names."""
    parts = []
    names = pd.read_csv(cfg["processed"] / "group_names.csv", keep_default_na=False)
    ref = dict(zip(names.group, names.reference_name)) if "reference_name" in names else {}
    desc_path = cfg["processed"] / "group_descriptions.csv"
    descs = pd.read_csv(desc_path).groupby("group").description.apply(list).to_dict() if desc_path.exists() else {}
    for gid, g in d[d.group >= 0].groupby("group"):            # by group number: g0, g1, g2 … (not g0, g10)
        name = g.group_name.iloc[0]
        info = f"{len(g)} thumbnails · {g.channel_handle.nunique()} channels"
        if ref.get(gid):                                       # hand name of an earlier run, same grouping
            info = f"hand name (earlier run): <b>{html.escape(str(ref[gid]))}</b> · " + info
        if not blind:
            info += f" · {g.label.value_counts().to_dict()}"
        said = "".join(f"<li>{html.escape(str(s))}</li>" for s in descs.get(gid, []))
        said = f"<details><summary>what SmolVLM2 saw (one sentence per typical thumbnail)</summary><ul>{said}</ul></details>" if said else ""
        parts.append(f"<h2>{html.escape(name)}</h2><p>{info}</p>{said}<div>")
        parts += [_img(cfg, r, blind) for r in g.sort_values("membership", ascending=False).head(n).itertuples()]
        parts.append("</div>")
    (cfg["out"] / filename).write_text(_page(cfg, "Groups: the most typical thumbnails per group", "".join(parts), blind),
                                     encoding="utf-8")


def element_gallery(cfg, d, n=10, blind=False, filename="elements.html"):
    """Per element: the n most "yes", the n nearest 0.5 / the cut and the n most "no". Check the answers by eye."""
    el = merge_checked(d, cfg, "elements.csv", "m4")
    cuts = load_cuts(cfg)
    kinds = cfg.get("element_kind", {})
    parts = []
    for name in cfg["elements"]:
        share = el[f"has_{name}"].mean()
        cut, status = cuts[name]["cut"], cuts[name]["status"]
        meaning = cfg["elements"][name]
        meaning = " / ".join(meaning) if isinstance(meaning, (list, tuple)) else str(meaning)
        kind = kinds.get(name, "clip")
        how = {"question": "SmolVLM2 yes-probability; yes = above 0.5",
               "measured": "rank within the channel; yes = above the channel's median",
               }.get(kind, f"CLIP score; yes = above the cut {cut:.3f} ({status})")
        acc = cuts[name].get("agreement")
        acc_txt = (f" · checked labels: {acc:.0%} right (baseline {cuts[name]['baseline']:.0%}, "
                   f"n = {cuts[name]['n_labeled']})" if acc is not None and "baseline" in cuts[name] else "")
        parts.append(f"<h2>{html.escape(name)}</h2><p><i>{html.escape(meaning)}</i><br>present in {share:.0%} of "
                     f"thumbnails · {html.escape(how)}{html.escape(acc_txt)}</p>")
        col = f"p_{name}"
        # thumbnails whose score is closest to the cut: shows whether the yes/no line is in the right place
        near = el.loc[(el[col] - cut).abs().sort_values().index[:n]].sort_values(col, ascending=False)
        for title, part in (("Most \"yes\" (should show it)", el.nlargest(n, col)),
                            (f"Near the cut {cut:.2f} (the unsure ones)", near),
                            ("Most \"no\" (should NOT show it)", el.nsmallest(n, col))):
            imgs = "".join(_img(cfg, r, blind, caption=f"{getattr(r, col):.2f} · "
                                                       f"{'yes' if getattr(r, 'has_' + name) else 'no'}")
                           for r in part.itertuples())   # score + yes/no under every image
            parts.append(f"<h4>{title}</h4><div>{imgs}</div>")
    (cfg["out"] / filename).write_text(_page(cfg, "Elements: do the answers match what you see?", "".join(parts), blind),
                                     encoding="utf-8")


def check_pages(cfg):
    """Blind check pages, written at the end of M4 (before any top/bottom comparison).

    Use them to fix group names and to drop elements whose scores are wrong.
    They hide top/bottom, so checking them cannot bias the later results.
    """
    d = _load(cfg)
    gallery(cfg, d, blind=True, filename="check_groups.html")
    element_gallery(cfg, d, blind=True, filename="check_elements.html")
    print("  check pages (labels hidden): outputs/check_groups.html, outputs/check_elements.html")


def summary(cfg, d, comp, pred):
    lines = ["# Summary", ""]
    if _banner(cfg):
        lines += [f"**{_banner(cfg)}**", ""]
    info_path = cfg["processed"] / "grouping.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    lines += [f"- Thumbnails: {len(d)} from {d.channel_handle.nunique()} channels "
              f"(top {int((d.label == 'top').sum())}, bottom {int((d.label == 'bottom').sum())})",
              f"- Grouping: {info.get('n_groups', '?')} groups · {info.get('method', '?')} · "
              f"channel look removed first: {info.get('channel_centred', '?')}", ""]
    for verdict in ("more in top", "more in bottom"):
        hits = comp[comp.verdict == verdict]
        lines.append(f"- **{verdict}:** " + (", ".join(f"{r['kind']} '{r['name']}' ({r['effect'] * 100:+.0f} pts)"
                                                       for _, r in hits.iterrows()) or "none"))
    if len(pred):
        lines += ["", "**Model test on unseen channels (AUC averaged per channel; 0.5 = coin flip):**"]
        lines += [f"- {r['model']}: {r['auc']:.2f} (own shuffled check {r['shuffled_mean']:.2f}, "
                  f"95% of shuffles {r['shuffled_low']:.2f}–{r['shuffled_high']:.2f}, p = {r['p']:.3f})"
                  for _, r in pred.iterrows()]
    lines += ["", "Association only: topic, title and timing also affect views."]
    (cfg["out"] / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def run(cfg):
    d = _load(cfg)
    comp = pd.read_csv(cfg["out"] / "compare.csv")
    pred_path = cfg["out"] / "predict_scores.csv"
    pred = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
    try:
        import plotly  # noqa: F401
    except ImportError:
        print("  plotly not installed: charts skipped")
    else:
        charts(cfg, d, comp, pred)                 # real errors inside the charts are not hidden
    gallery(cfg, d)
    element_gallery(cfg, d)
    summary(cfg, d, comp, pred)
