# Human-only part

Content:
- a nearest-neighbour view of thumbnail fingerprints (`knn_neighbours.py`, results in `results/`)
- a short log: what was done, where it got stuck, what was looked up (`LOG.md`)
- a comparison with the model and with the AI-assisted look-alike analysis in `results/run-v1/`

Written by an outside contributor without generative AI. Maintainer changes after review
(channel aliases, noise band on top/bottom only, output folders, summary tables, chart layout)
are separate commits in the history; the kNN method is unchanged.

## knn_neighbours.py

For each thumbnail, the kNN score is the average closeness (CLIP fingerprints, centred once
over all thumbnails) to its 10 nearest **top** thumbnails from **other** channels. Per channel,
the AUC shows how well this score separates the channel's top thumbnails from its bottom ones
(0.5 = chance). The same is done for the model score (`p_top`) for comparison. Each AUC has a
95% band from 200 within-channel label shuffles (seed 42).

How to run (from the project root, after a full run up to M6):

    uv run python human-only/knn_neighbours.py --root . --run v1 --k 10

On the fake demo data: `--root .fake_run --run fake`.

Outputs:
- `human-only/results/` (public, channels as ch01, ch02, …): `knn_channels.png`,
  `knn_vs_model.png`, `knn_channels.csv`, `knn_summary.csv`
- `outputs/run-<id>/human-only/knn_scores.csv` (local, one row per thumbnail, git-ignored)

## Results (run v1, 37 channels, top/bottom thumbnails)

- kNN mean AUC **0.605**, model **0.596**: both separate top from bottom above chance.
- Difference kNN − model per channel **+0.009** (95% −0.023 to +0.040): about equal.
- Rank agreement (Spearman) between the two scores **0.28**: they often rank different
  thumbnails high, so they partly use different cues.
- For comparison, the AI-assisted look-alike analysis (share of top among the 10 nearest
  thumbnails from other channels, fingerprints centred per channel) reaches **0.637**: a
  different scoring rule under different design choices, with a similar result.

How to read the charts:
- `knn_channels.png`: one dot per channel (top: kNN, bottom: model); the grey bar is that
  channel's chance range; a diamond = above chance for that channel.
- `knn_vs_model.png`: both scores per channel side by side; the grey line shows the gap.

Limitation: each channel has only a few dozen top and bottom thumbnails, so single-channel
AUCs vary a lot; the mean over channels is the result.
