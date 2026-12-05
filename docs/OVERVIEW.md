# Overview: how the pipeline works

Back to the [README](../README.md).

## 1. Design in one paragraph
Each channel is compared only with itself. A video's **views ratio** = its views ÷ the median views of the channel's 20 uploads closest in time; the highest 20% per channel are **top**, the lowest 20% **bottom**. We then ask two questions: (1) does a visual group or element appear more often among a channel's top thumbnails than among its bottom ones, averaged over channels? (2) can a model that sees only the thumbnail tell top from bottom on channels it never saw? All analysis choices are frozen in a git tag before the comparison is run.

## 2. Pipeline M1–M7
| Step | Tool | What it does | Main output (local) |
|---|---|---|---|
| **M1 Collect** | YouTube Data API v3 | reads each channel's uploads (newest first) until enough eligible videos: ≥ 181 s, 6–36 months old, no live streams, premieres or Shorts; downloads the 320×180 thumbnail; logs every skipped video with its reason | `data/interim/videos.csv`, `data/raw/<video_id>.jpg` |
| **M2 Label** | pandas | views ratio per video; top / middle / bottom per channel; drops channels with fewer than 30 eligible videos | `labeled.csv` |
| **M3 Group** | OpenCLIP ViT-B/32 + scikit-learn | fingerprint (512 numbers) per thumbnail, padded to square; PCA to 50 dimensions → HDBSCAN; if more than 40% stay ungrouped → KMeans (k by best silhouette, 10–25). Channel-look rule: if more than half the groups are over 60% one channel, each channel's average fingerprint is subtracted and grouping runs again. 2-D map with UMAP (display only) | `fingerprints.npz`, `groups.csv` |
| **M4 Describe** | SmolVLM2-2.2B (run v1) or CLIP text (run v0) + numpy | names the groups; marks each element yes/no per thumbnail; measures colourfulness, brightness, contrast, clutter; writes blind check pages (top/bottom hidden) | `elements.csv`, `group_names.csv`, check pages |
| **M5 Compare** | numpy / scipy | per group and element: share among top − share among bottom per channel, averaged over channels; 95% t-interval over channels; shuffle test within channels (5,000 shuffles); Benjamini–Hochberg correction at 10% | `compare.csv` |
| **M6 Predict** | scikit-learn | logistic regression on channel-centred fingerprints (plus an element-only model and a raw-fingerprint model); 5 folds split by channel, so each channel is scored by a model that never saw it; AUC per channel, averaged; each model's own shuffled check | `predict_scores.csv`, `predictions.csv` |
| **M7 Show** | Plotly | map, comparison chart, model chart, gallery, summary; every fake-mode page is marked FAKE DATA | `outputs/*.html`, `summary.md` |

**Checker.** At the end of M6 a model trained on all top/bottom thumbnails is saved. `uv run python -m beyond_click.checker <image.jpg>` prints a top-likelihood and the nearest group for any thumbnail. It shows what appeared more often in top thumbnails of the channels we collected; it does not predict views.

**Fake mode.** `run_pipeline.py --fake` makes 120 drawn thumbnails in 3 channels with a planted pattern ("face + text" gets more views, "product" fewer) and runs the whole chain without API key or model downloads. Everything goes to `.fake_run/`; real folders are never touched.

## 3. Settings
All settings (video rules, models, element questions with their exact wording, statistics, the rule for a finding) live in `config.yaml`. They are frozen in a git tag before a run's top/bottom comparison: `analysis-v0` for the first run (13 channels), `analysis-v1` for the full run. A change after that means a new run, reported next to the old one.
