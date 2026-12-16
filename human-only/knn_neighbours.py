import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import pairwise_distances, roc_auc_score
from scipy.stats import rankdata, t as t_dist
from beyond_click.m7_explain import spearman_rows
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"   # public, aggregated only (aliases)


def load_dsets_for_knn(embed_fname: str, label_fname: str, preds_fname: str):
    with np.load(embed_fname) as data:
        ids = data["ids"]
        X = data["X"].astype(np.float32)
    meta = pd.read_csv(label_fname)
    meta = meta.set_index("video_id").reindex(ids)
    # keep = meta["channel_handle"].notna().to_numpy()
    # X, ids, meta = X[keep], ids[keep], meta[keep].reset_index(names="video_id")
    #### pray to god that labeled.csv didn't have NA in channel handles at any point
    labels = meta["label"].to_numpy()
    labels = (labels == 'top').astype(np.int32)
    # print(np.unique(labels, return_counts=True))
    channels = meta["channel_handle"].to_numpy()

    meta = pd.read_csv(preds_fname)
    meta = meta.set_index("video_id").reindex(ids)
    p_top = meta["p_top"].to_numpy()

    return ids, X, labels, channels, p_top


def channel_aliases(channels_fname: str, ch_unique) -> dict:
    """Map each channel handle to its public alias ch01, ch02, ... (order of channels.local.yaml)."""
    with open(channels_fname, encoding="utf-8") as f:
        listed = yaml.safe_load(f)["channels"]
    norm = lambda h: str(h).strip().lstrip("@").lower()
    order = {norm(h): i for i, h in enumerate(listed)}
    missing = [c for c in ch_unique if norm(c) not in order]
    if missing:   # never fall back to real handles in public files
        raise SystemExit(f"{len(missing)} channel(s) not found in {channels_fname}; nothing written.")
    return {c: f"ch{order[norm(c)] + 1:02d}" for c in ch_unique}


def knn_scores(X, labels, channels, k, metric="euclidean"):
    """
    Function to calculate the knn scores to the nearest k neighbors
    """
    #### centre the data
    X = X - X.mean(axis=0, keepdims=True)

    # metric
    if metric == "cosine":
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        closeness = Xn @ Xn.T
    elif metric == "euclidean":
        closeness = -pairwise_distances(X, metric="euclidean")
    else:
        raise ValueError("metric must be one of 'cosine' or 'euclidean'")

    excluded = channels[:, None] == channels[None, :] # ignore same channel videos
    excluded |= (labels != 1)[None, :] # ignore videos that are not top-1

    closeness[excluded] = -np.inf  # ignore neighbours of same channel

    top = -np.partition(-closeness, k - 1, axis=1)[:, :k]
    return top.mean(axis=1)


def auc_by_channel(knns, labels, channels, ch_unique):
    out = np.full(len(ch_unique), np.nan)
    for i, c in enumerate(ch_unique):
        m = channels == c
        # print(labels[m].shape)
        # print(knns[m].shape)
        if 0 < labels[m].sum() < m.astype(np.int32).sum():
            out[i] = roc_auc_score(labels[m], knns[m])
    return out


def shuffled_band(knns, labels, channels, ch_unique, n_shuffles=200, seed=42):
    rng = np.random.default_rng(seed)

    null_aucs = np.empty((n_shuffles, len(ch_unique)))
    for i in range(n_shuffles):
        y_shuf = labels.copy()
        for c in ch_unique:
            m = channels == c
            y_shuf[m] = rng.permutation(labels[m])
        null_aucs[i] = auc_by_channel(knns, y_shuf, channels, ch_unique)
    lowerbound, upperbound = np.nanpercentile(null_aucs, [2.5, 97.5], axis=0)
    return lowerbound, upperbound


def visualize_auc_scores(auc_list, lbub_list, aliases, title_list, takeaway):
    """One wide panel per score: a dot per channel, its shuffled band as a grey bar."""
    n_axes = len(auc_list)
    x = np.arange(len(aliases))
    fig, axs = plt.subplots(n_axes, 1, figsize=(14, 4.2 * n_axes), sharex=True)
    for i in range(n_axes):
        ax = axs[i]
        lb, ub = lbub_list[i]
        above = auc_list[i] > ub
        ax.vlines(x, lb, ub, color="0.8", lw=6, label="95% shuffled band (chance)")
        ax.scatter(x[~above], auc_list[i][~above], color="#0072B2", s=30, zorder=3,
                   label="AUC per channel")
        ax.scatter(x[above], auc_list[i][above], color="#0072B2", marker="D", s=36, zorder=3,
                   label=f"above its band ({above.sum()} of {len(x)})")
        ax.axhline(0.5, ls="--", color="k", lw=1)
        ax.set_ylim(0.2, 1.0)
        ax.set_ylabel("AUC")
        ax.set_title(title_list[i], loc="left", fontsize=11)
        ax.legend(loc="upper right", fontsize=8, ncol=3)
    axs[-1].set_xticks(x, aliases, rotation=90, fontsize=8)
    fig.suptitle(takeaway, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plt.savefig(RESULTS_DIR / "knn_channels.png", dpi=200, bbox_inches="tight")
    plt.close()


def knn_vs_model_scores(auc_knn, auc_model, aliases, takeaway):
    x = np.arange(len(aliases))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.vlines(x, np.minimum(auc_knn, auc_model), np.maximum(auc_knn, auc_model), color="0.85", lw=2)
    ax.scatter(x, auc_knn, color="#0072B2", marker="o", s=34, zorder=3,
               label=f"kNN (mean {np.nanmean(auc_knn):.3f})")
    ax.scatter(x, auc_model, color="#E69F00", marker="s", s=30, zorder=3,
               label=f"model (mean {np.nanmean(auc_model):.3f})")
    ax.axhline(0.5, ls="--", color="k", lw=1)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.2, 1.0)
    ax.set_xticks(x, aliases, rotation=90, fontsize=8)
    ax.set_title(takeaway, loc="left", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    plt.savefig(RESULTS_DIR / "knn_vs_model.png", dpi=200, bbox_inches="tight")
    plt.close()


def mean_with_ci(values):
    """Mean over channels with a 95% t-interval over channels."""
    v = values[~np.isnan(values)]
    half = t_dist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--run", type=str, default="fake")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    v = args.verbose
    root = Path(args.root)
    local_dir = root / "outputs" / f"run-{args.run}" / "human-only"   # local only (git-ignored)

    ids, X, labels, channels, p_top = load_dsets_for_knn(
        embed_fname=root / f"data/processed/run-{args.run}/fingerprints.npz",
        label_fname=root / f"data/interim/run-{args.run}/labeled.csv",
        preds_fname=root / f"data/processed/run-{args.run}/predictions.csv")
    ch_unique = np.unique(channels)
    alias = channel_aliases(root / "channels.local.yaml", ch_unique)
    order = np.argsort([alias[c] for c in ch_unique])     # show channels as ch01, ch02, ...
    ch_unique = ch_unique[order]
    aliases = [alias[c] for c in ch_unique]

    if v:
        print(f"Shape of embeddings: {X.shape}")
        print(f"Shape of labels: {labels.shape}")
        print(f"Shaep of channels: {channels.shape}")
        print(f"Shape of p_top: {p_top.shape}")
        print(f"Amongst them non-nan: {p_top[~np.isnan(p_top)].shape}")

    # KNN score calculation
    knns = knn_scores(X, labels, channels, k=args.k, metric="euclidean")

    if v:
        print(f"Shape of the KNN scores: {knns.shape}")

    # AUC by channel (top/bottom only: the thumbnails that have a model prediction)
    has_pred = ~np.isnan(p_top)
    y_ev, ch_ev = labels[has_pred], channels[has_pred]

    auc = auc_by_channel(knns[has_pred], y_ev, ch_ev, ch_unique)
    auc_model = auc_by_channel(p_top[has_pred], y_ev, ch_ev, ch_unique)

    if v:
        print(f"AUC by channels of KNN: {auc}")
        print(f"AUC by channels of model: {auc_model}")

    # shuffled bands: both on the same top/bottom thumbnails as the AUC
    shub = []
    lb, ub = shuffled_band(knns[has_pred], y_ev, ch_ev, ch_unique)
    shub.append((lb, ub))

    lb, ub = shuffled_band(p_top[has_pred], y_ev, ch_ev, ch_unique)
    shub.append((lb, ub))

    sp_p = rankdata(p_top[has_pred])
    sp_k = rankdata(knns[has_pred])
    spearman = spearman_rows(sp_p, sp_k)
    if v:
        print(f"Spearman of model vs knn: {spearman}")

    knn_mean, knn_lo, knn_hi = mean_with_ci(auc)
    model_mean, model_lo, model_hi = mean_with_ci(auc_model)
    diff_mean, diff_lo, diff_hi = mean_with_ci(auc - auc_model)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    visualize_auc_scores(
        auc_list=[auc, auc_model],
        lbub_list=shub,
        aliases=aliases,
        title_list=[f"kNN score (k={args.k})", "model score (p_top)"],
        takeaway=f"Mean AUC over {int((~np.isnan(auc)).sum())} channels: kNN {knn_mean:.3f}, "
                 f"model {model_mean:.3f} (0.5 = chance); diamonds = above chance for that channel",
    )
    knn_vs_model_scores(
        auc_knn=auc,
        auc_model=auc_model,
        aliases=aliases,
        takeaway=f"kNN vs model per channel: difference {diff_mean:+.3f} "
                 f"(95% {diff_lo:+.3f} to {diff_hi:+.3f}), rank agreement {spearman:.2f}",
    )

    # local only: one row per thumbnail (real handles and video ids)
    pd.DataFrame({
        "video_id": ids,
        "channels": channels,
        "label": labels,
        "knn_scores": knns,
    }).to_csv(local_dir / "knn_scores.csv", index=False)

    # public: aggregated, aliases only
    pd.DataFrame({
        "channel": aliases,
        "knn_auc": auc, "knn_band_low": shub[0][0], "knn_band_high": shub[0][1],
        "model_auc": auc_model, "model_band_low": shub[1][0], "model_band_high": shub[1][1],
    }).round(4).to_csv(RESULTS_DIR / "knn_channels.csv", index=False)
    pd.DataFrame([{
        "run": args.run, "k": args.k, "channels": int((~np.isnan(auc)).sum()),
        "thumbnails_top_bottom": int(has_pred.sum()),
        "knn_auc_mean": knn_mean, "knn_auc_low": knn_lo, "knn_auc_high": knn_hi,
        "model_auc_mean": model_mean, "model_auc_low": model_lo, "model_auc_high": model_hi,
        "diff_mean": diff_mean, "diff_low": diff_lo, "diff_high": diff_hi,
        "knn_channels_above_band": int((auc > shub[0][1]).sum()),
        "model_channels_above_band": int((auc_model > shub[1][1]).sum()),
        "spearman_knn_model": spearman,
    }]).round(4).to_csv(RESULTS_DIR / "knn_summary.csv", index=False)
    print(f"saved: {RESULTS_DIR}/knn_channels.png, knn_vs_model.png, knn_channels.csv, knn_summary.csv; "
          f"{local_dir}/knn_scores.csv")
