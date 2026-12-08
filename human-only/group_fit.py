import numpy as np
from sklearn.decomposition import PCA
import torch
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from beyond_click.m3_group import pad_square, load_clip
from beyond_click import config
import argparse
import pandas as pd


def load_img(video_id, fake=False):
    p = Path(f"../.fake_run/data/raw/{video_id}.jpg") if fake else Path(f"data/raw/{video_id}.jpg")
    return Image.open(p) if p.exists() else None


def to_grid(t):
    t = t[0, 1:]
    t = torch.nn.functional.layer_norm(t, t.shape[-1:])
    # print(t.shape)
    n = int(t.shape[0] ** 0.5)
    return t.reshape(n, n, -1).numpy()


def norm_map(g):
    m = np.linalg.norm(g, axis=-1)
    lo, hi = np.percentile(m, [2, 98])
    return np.clip((m - lo) / (hi - lo + 1e-8), 0, 1)


def pca_rgb(g):
    flat = g.reshape(-1, g.shape[-1])
    p = PCA(3).fit_transform(flat)
    lo, hi = np.percentile(p, [2, 98], axis=0)
    return np.clip((p - lo) / (hi - lo + 1e-8), 0, 1).reshape(*g.shape[:2], 3)

def load_model_forvis():
    dummy_cfg = config.load()
    model, preprocess, device = load_clip(cfg=dummy_cfg)
    model.eval()
    print(model)
    return model, preprocess, device

def show_conv1_weights(model, x_by: int = 8, y_by: int = 8, verbose: bool = False):
    """
    Function to show the weights of x*y convolutions in the first convolution layer of the visual transformer layer in the model.
    Specifically tailored to work with the CLIP model.
    Resulting plots saved to results directory.
    """
    if x_by * y_by > 768:
        raise IndexError("CLIP's vistransform convolution layer only has 768 convolution channels")
    weights = model.visual.conv1.weight.detach().cpu()
    w = weights.clone()
    w = (w - w.amin(dim=(1, 2, 3), keepdim=True)) / (
            w.amax(dim=(1, 2, 3), keepdim=True) - w.amin(dim=(1, 2, 3), keepdim=True) + 1e-8
    )

    fig, axes = plt.subplots(x_by, y_by, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(w[i].permute(1, 2, 0).cpu().numpy())
        ax.axis("off")
        ax.set_title(f"{i}")
    plt.suptitle(f"First {x_by * y_by} patch-embedding filters")  # for clip there's 768 in total
    plt.tight_layout()
    plt.savefig(f"human-only/results/vistransform_convolution_weights.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()


def show_visual_posembed_cosim(model, verbose: bool = False):
    """
    Function to visualize the positional embeddings of the visual transformer layer in the model.
    Specifically tailored to work with the CLIP model.
    Resulting plots saved to results directory.
    """
    pos = model.visual.positional_embedding.detach().cpu().float()
    patch_pos = pos[1:]  # drop cls token

    cosim = torch.nn.functional.cosine_similarity(patch_pos.unsqueeze(1), patch_pos.unsqueeze(0), dim=-1)
    plt.figure(figsize=(10, 10))
    plt.imshow(cosim.numpy(), cmap='magma', vmin=-1, vmax=1)
    plt.colorbar(label="Cosine similarity")
    plt.title(f"Positional embedding similarity (patch positions)")
    plt.xlabel("Patch position")
    plt.ylabel("Patch position")
    plt.tight_layout()
    plt.savefig(f"human-only/results/vistransform_positional_embeddings_byposition.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()

    fig, axes = plt.subplots(7, 7, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(cosim[i].reshape(7, 7), cmap="magma", vmin=-1, vmax=1)
        ax.axis("off")
        # ax.set_title(f"position: {i//7, i%7}")
    plt.suptitle(f"Positional embedding similarity (patch-dependent)")
    plt.savefig(f"human-only/results/vistransform_positional_embeddings_bypatch.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()


def show_visual_residual_blocks(model, preprocess, device, video_id: str,
                                block_ids: list[int] = [0], verbose: bool = False):
    """
    Shows the selected residual blocks of the model, on a given thumbnail.
    """
    pil = Image.open(f"data/raw/{video_id}.jpg").convert("RGB")
    x = preprocess(pad_square(pil)).unsqueeze(0).to(device)
    img = np.array(pad_square(pil).resize((224, 224)))
    blocks = model.visual.transformer.resblocks

    outs = {}

    def make_hook(k):
        def hook(m, inp, out):
            outs[k] = out.detach()

        return hook

    hooks = [blocks[k].register_forward_hook(make_hook(k)) for k in block_ids]
    with torch.no_grad():
        model.encode_image(x)
    for h in hooks:
        h.remove()

    fig, axes = plt.subplots(2, len(block_ids), figsize=(3 * len(block_ids), 8), squeeze=False)
    for col, k in enumerate(block_ids):
        g = to_grid(outs[k])
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(img)
            if row == 0:
                ax.imshow(norm_map(g), extent=(0, 224, 224, 0), interpolation="bilinear", cmap="inferno", alpha=0.8)
                ax.set_title(f"Block {k}, norm")
            else:
                ax.imshow(pca_rgb(g), extent=(0, 224, 224, 0), interpolation="bilinear", alpha=0.8)
                ax.set_title(f"Block {k}, pca")
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"human-only/results/vistransform_resblocks_hooked_thumbnail.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()

# that was analyze_grouping. Now visualize_grouping

def load_dset_groups() -> pd.DataFrame:
    df = pd.read_csv("data/processed/run-v1/groups.csv")
    return df

def group_scatterplot(df: pd.DataFrame, verbose=False):
    groups = df["group"].unique()
    cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(14, 10))
    for i, g in enumerate(groups):
        sub = df[df["group"] == g]
        ax.scatter(sub["map_x"], sub["map_y"], s=25, color=cmap(i % cmap.N), alpha=0.8, label=str(g))

    low = df[df["membership"] <= 0.1]
    ax.scatter(low["map_x"], low["map_y"],
               s=70, facecolors="none", edgecolors="blue", linewidths=1.5,
               label="membership ≤ 0.1")

    ax.set_xlabel("map_x")
    ax.set_ylabel("map_y")
    ax.legend(loc="best", fontsize="small")
    plt.tight_layout()
    plt.savefig(f"human-only/results/groups_scatterplot.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()
    print(f"elements with low membership: {len(low)}")


def lowest_analysis(df: pd.DataFrame, verbose=False):
    n = 10  # n is set to 10. potential to have it passed as an argument at some point
    lowest = df.nsmallest(10, "membership")
    best = df.loc[df.groupby("group")["membership"].idxmax(), ["group", "video_id", "membership"]]
    best_vid = best.set_index("group")["video_id"]
    best_mem = best.set_index("group")["membership"]
    lowest["group_best_video_id"] = lowest["group"].map(best_vid)
    lowest["group_best_membership"] = lowest["group"].map(best_mem)

    xy_all = df[["map_x", "map_y"]].to_numpy()
    xy_low = lowest[["map_x", "map_y"]].to_numpy()
    dists = np.linalg.norm(xy_low[:, None, :] - xy_all[None, :, :], axis=2)  # (10, N)

    self_pos = df.index.get_indexer(lowest.index)
    dists[np.arange(len(lowest)), self_pos] = np.inf

    nn_pos = dists.argmin(axis=1)
    nn = df.iloc[nn_pos]
    lowest["nearest_video_id"] = nn["video_id"].to_numpy()
    lowest["nearest_group"] = nn["group"].to_numpy()
    lowest["nearest_membership"] = nn["membership"].to_numpy()
    lowest["nearest_dist"] = dists[np.arange(len(lowest)), nn_pos]

    name_col = "name" if "name" in df.columns else None
    cols = ([name_col] if name_col else []) + [
        "video_id", "membership", "group",
        "group_best_video_id", "group_best_membership",
        "nearest_video_id", "nearest_group", "nearest_membership", "nearest_dist"]
    print(lowest[cols].to_string(index=name_col is None))

    fig, axs = plt.subplots(nrows=n, ncols=3, figsize=(12, 3*n))
    for i, row_obj in enumerate(lowest.iterrows()):
        row = row_obj[1]
        ax = axs[i]
        vidid = row["video_id"]
        vidid_best = row["group_best_video_id"]
        vidid_near = row["nearest_video_id"]
        img_lowest = load_img(vidid)
        img_highest = load_img(vidid_best)
        img_nearest = load_img(vidid_near)
        ax[0].imshow(img_lowest)
        ax[0].axis('off')
        ax[0].set_title(f"membership: %{row["membership"]*100:.2f}, group: {row["group"]}")
        ax[1].imshow(img_highest)
        ax[1].axis('off')
        ax[1].set_title(f"best in group: %{row["group_best_membership"]*100:.2f}")
        ax[2].imshow(img_nearest)
        ax[2].axis('off')
        ax[2].set_title(
            f"nearest element: {row["nearest_group"]} with membership: %{row["nearest_membership"]*100:.2f}")
    plt.savefig(f"human-only/results/groups_lowestonly_compared.jpg", dpi=500, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video_id", type=str, default="1_7bguKufio")
    p.add_argument("--block_ids", nargs="+", type=int, default=[0, 5, -2])
    p.add_argument("--verbose", action="store_true")

    args = p.parse_args()
    v = args.verbose
    m, p, d = load_model_forvis()
    print(f"Model loaded succesfully")
    show_conv1_weights(model=m, verbose=v)
    print(f"Convolution weights visualized")
    show_visual_posembed_cosim(model=m, verbose=v)
    print(f"Positional embeddings visualized")
    show_visual_residual_blocks(model=m, preprocess=p, device=d, video_id=args.video_id, block_ids=args.block_ids, verbose=v)
    print(f"Residual blocks visualized")
    # done with analysis. now onto visualization

    df = load_dset_groups()
    print(f"Groups dataset loaded succesfully")
    group_scatterplot(df=df, verbose=v)
    print(f"Scatterplot of groups created")
    lowest_analysis(df=df, verbose=v)
    print(f"Analysis of lowest membership elements complete")

