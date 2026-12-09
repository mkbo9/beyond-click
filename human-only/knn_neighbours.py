import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, roc_auc_score
from scipy.stats import rankdata
from beyond_click.m7_explain import spearman_rows
import matplotlib.pyplot as plt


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

    return X, labels, channels, p_top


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


def visualize_auc_scores(auc_list, lbub_list, ch_unique, title_list):
    n_axes = len(auc_list)
    n_xticks = len(ch_unique)

    x = np.arange(n_xticks)
    fig, axs = plt.subplots(n_axes, 1, figsize=(6, n_axes*6))
    for i in range(n_axes):
        ax = axs[i]
        lb, ub = lbub_list[i]
        ax.plot(x, auc_list[i], label="AUC/channel")
        ax.fill_between(x, lb, ub, alpha=0.3, label="95-shuffled-band")
        ax.axhline(0.5, ls="--", color="k")
        ax.set_xticks(x, ch_unique, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("AUC")
        ax.set_title(title_list[i])
        ax.legend()
    plt.savefig("./human-only/results/knn_channels.png", dpi=400, bbox_inches="tight")
    plt.close()

def knn_vs_model_scores(auc_knn, auc_model, ch_unique):
    x = np.arange(len(ch_unique))

    fig = plt.figure(figsize=(12, 8))
    plt.plot(x, auc_knn, label="AUC of KNN")
    plt.plot(x, auc_model, label="AUC of AIModel")
    plt.axhline(0.5, ls="--", color="k")
    plt.ylabel("AUC")
    plt.xticks(x, ch_unique, rotation=30, ha="right", fontsize=7)
    plt.ylim(-0.05, 1.05)
    plt.yticks(np.arange(0, 1.01, 0.1))
    plt.title("KNN vs Model on predictions")
    plt.legend()
    plt.savefig("./human-only/results/knn_vs_model.png", dpi=400, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--run", type=str, default="fake")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    v = args.verbose
    # df_embeds = load_embeds_to_df(filename=args.root + "/data/processed/run-fake/fingerprints.npz")
    # df_labels = pd.read_csv(args.root + "/data/interim/run-fake/labeled.csv")

    X, labels, channels, p_top = load_dsets_for_knn(embed_fname=args.root + f"/data/processed/run-{args.run}/fingerprints.npz",
                                                    label_fname=args.root + f"/data/interim/run-{args.run}/labeled.csv",
                                                    preds_fname=args.root + f"/data/processed/run-{args.run}/predictions.csv")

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


    # AUC by channel
    has_pred = ~np.isnan(p_top)
    y_ev, ch_ev = labels[has_pred], channels[has_pred]

    auc = auc_by_channel(knns[has_pred], y_ev, ch_ev, np.unique(channels))
    auc_model = auc_by_channel(p_top[has_pred], y_ev, ch_ev, np.unique(channels))

    if v:
        print(f"AUC by channels of KNN: {auc}")
        print(f"AUC by channels of model: {auc_model}")

    # shuffled bands
    shub = []
    lb, ub = shuffled_band(knns, labels, channels, np.unique(channels))
    shub.append((lb, ub))

    lb, ub = shuffled_band(p_top[has_pred], y_ev, ch_ev, np.unique(channels))
    shub.append((lb, ub))

    sp_p = rankdata(p_top[has_pred])
    sp_k = rankdata(knns[has_pred])
    if v:
        print(f"Spearman of model vs knn: {spearman_rows(sp_p, sp_k)}")

    # print(df["ids"][:10])

    visualize_auc_scores(
        auc_list=[auc, auc_model],
        lbub_list=shub,
        ch_unique=np.unique(channels),
        title_list=[f"KNN AUC; k={args.k}", f"model AUC"],
    )
    knn_vs_model_scores(
        auc_knn=auc,
        auc_model=auc_model,
        ch_unique=np.unique(channels),
    )
    df = pd.DataFrame({
        "channels": channels,
        "knn_scores": knns,
    })
    df.to_csv(args.root + f"/outputs/run-{args.run}/human-only/knn_scores.csv")
    df = pd.DataFrame({
        "channels": np.unique(channels),
        "knn_auc": auc
    })
