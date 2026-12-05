"""M6 Predict: can a model tell top from bottom thumbnails on channels it never saw?

Model : logistic regression on channel-centred fingerprints (each channel's average look removed).
Test  : leave channels out (GroupKFold): the test channels are never seen in training.
Score : AUC per test channel, then averaged (0.5 = coin flip, 1.0 = perfect). This is the headline:
        "top" is defined inside a channel, so ranking is judged inside each channel.
Models: fingerprint model (headline) · element-only model (p_ scores of the elements M5 compared, i.e. not
        uninformative / unreliable) · the fingerprint model on raw fingerprints (how much the channel look disturbs).
Check : EVERY model gets its own shuffled check: top/bottom shuffled within each channel `model_shuffles`
        times (default 100), the model refitted each time. p = (1 + shuffles with AUC ≥ the real AUC) / (1 + shuffles).
Writes (docs/INTERFACES.md): outputs/predict_scores.csv · outputs/predict_channels.csv (AUC per model and channel)
                             · data/processed/predictions.csv
At the end it trains the checker on all top/bottom thumbnails → models/checker.joblib (see checker.py).
"""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .store import centre_by_channel, load_fingerprints, load_labeled, merge_checked


def predict_unseen_channels(X, y, channels):
    """For every thumbnail: the model's top-likelihood, from a model that never saw its channel."""
    p = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=min(5, len(np.unique(channels)))).split(X, y, channels):
        # C=0.1: strong regularisation, because there are few thumbnails and many numbers per thumbnail
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        model.fit(X[train], y[train])
        p[test] = model.predict_proba(X[test])[:, 1]
    return p


def channel_aucs(y, p, channels) -> dict:
    """channel → AUC (channels with both top and bottom thumbnails)."""
    return {c: roc_auc_score(y[channels == c], p[channels == c])
            for c in np.unique(channels) if len(set(y[channels == c])) == 2}


def scores(y, p, channels) -> dict:
    per_channel = list(channel_aucs(y, p, channels).values())
    return dict(auc=float(np.mean(per_channel)),            # headline: average of per-channel AUCs
                auc_pooled=float(roc_auc_score(y, p)),      # all channels thrown together (for reference)
                auc_min_channel=float(min(per_channel)), auc_max_channel=float(max(per_channel)))


def shuffled_check(X, y, ch, rng, n) -> dict:
    """The same model on labels shuffled within each channel, n times → what "no pattern" looks like."""
    aucs = []
    for _ in range(n):
        y_s = y.copy()
        for c in np.unique(ch):
            m = ch == c
            y_s[m] = rng.permutation(y_s[m])
        aucs.append(scores(y_s, predict_unseen_channels(X, y_s, ch), ch)["auc"])
    return np.array(aucs)


def compared_elements(cfg) -> list:
    """Elements that M5 actually compared (not uninformative / unreliable)."""
    comp = pd.read_csv(cfg["out"] / "compare.csv")
    keep = comp[(comp.kind == "element") & ~comp.verdict.isin(["uninformative", "unreliable"])]
    return [e for e in cfg["elements"] if e in set(keep.name)]


def run(cfg) -> pd.DataFrame:
    df = load_labeled(cfg)
    X_raw = load_fingerprints(cfg, df.video_id)              # matched by video id, never by row order
    X_centred = centre_by_channel(X_raw, df.channel_handle)  # uses all thumbnails, no labels
    el = merge_checked(df[["video_id"]], cfg, "elements.csv", "m4")
    keep = df.label.isin(["top", "bottom"]).to_numpy()       # the middle 60% is not used
    d = df[keep].reset_index(drop=True)
    y = (d.label == "top").astype(int).to_numpy()
    ch = d.channel_handle.to_numpy()
    cols = ["model", "features", "auc", "auc_pooled", "auc_min_channel", "auc_max_channel",
            "shuffled_mean", "shuffled_low", "shuffled_high", "p", "n_shuffles"]
    if len(np.unique(ch)) < 2:
        print("  M6 needs at least 2 channels (better 3+): skipped")
        pd.DataFrame(columns=cols).to_csv(cfg["out"] / "predict_scores.csv", index=False)
        return pd.DataFrame()

    used = compared_elements(cfg)
    models = [("fingerprint model", "channel-centred fingerprints", X_centred[keep]),
              ("element-only model", ", ".join(used), el[[f"p_{e}" for e in used]].to_numpy()[keep] if used else None),
              ("fingerprint model, raw (not centred)", "raw fingerprints", X_raw[keep])]
    n = int(cfg.get("model_shuffles", 100))
    rng = np.random.default_rng(cfg["seed"])
    results, per_channel = [], []
    for name, features, X in models:
        if X is None:
            print(f"  {name}: skipped (no compared elements)")
            continue
        t = time.perf_counter()
        p = predict_unseen_channels(X, y, ch)
        if name == "fingerprint model":
            pd.DataFrame(dict(video_id=d.video_id, label=d.label, p_top=p.round(3))).to_csv(
                cfg["processed"] / "predictions.csv", index=False)
        s = scores(y, p, ch)
        for c, a in channel_aucs(y, p, ch).items():
            per_channel.append(dict(model=name, channel_handle=c, auc=round(a, 4),
                                    n_top=int(y[ch == c].sum()), n_bottom=int((1 - y[ch == c]).sum())))
        sh = shuffled_check(X, y, ch, rng, n)                # this model's own noise check
        results.append(dict(model=name, features=features, **s, shuffled_mean=sh.mean(),
                            shuffled_low=np.quantile(sh, 0.025), shuffled_high=np.quantile(sh, 0.975),
                            p=(1 + (sh >= s["auc"] - 1e-12).sum()) / (1 + n), n_shuffles=n))
        print(f"  {name}: AUC {s['auc']:.3f} · shuffled {sh.mean():.3f} "
              f"(95% of shuffles {np.quantile(sh, 0.025):.3f}–{np.quantile(sh, 0.975):.3f}) · "
              f"p = {results[-1]['p']:.3f} · {time.perf_counter() - t:.0f} s", flush=True)

    out = pd.DataFrame(results, columns=cols).round(4)
    out.to_csv(cfg["out"] / "predict_scores.csv", index=False)
    pd.DataFrame(per_channel).to_csv(cfg["out"] / "predict_channels.csv", index=False)
    from .checker import train                  # final model for scoring new thumbnails (every run retrains it)
    train(cfg)
    return out
