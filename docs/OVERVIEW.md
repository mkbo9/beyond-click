# Overview: how the pipeline works

Back to the [README](../README.md).

## 1. Design in one paragraph
Each channel is compared only with itself. A video's **views ratio** = its views ÷ the median views of the channel's 20 uploads closest in time; the highest 20% per channel are **top**, the lowest 20% **bottom**. We then ask two questions: (1) does a visual group or element appear more often among a channel's top thumbnails than among its bottom ones, averaged over channels? (2) can a model that sees only the thumbnail tell top from bottom on channels it never saw? All analysis choices are published before the comparison is run.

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
| **Reports** (`run_reports.py`) | pandas / scikit-learn | after M6: the comparison again on the new channels only (same code and settings), the models' per-channel AUCs of those channels (no refit), the element-only model on the current element list, the model's behaviour by slice | `new-only/`, `slices/`, `element_model.csv` |
| **Explain** (`run_explain.py`) | matplotlib, UMAP, OpenCLIP text encoder | charts of Phase I and the Phase II techniques (below); reads the run's files only, writes each call to a new folder and never overwrites | `viz/a<N>/` (+ `public/` = aggregated files) |

**Checker.** At the end of M6 a model trained on all top/bottom thumbnails is saved. `uv run python -m beyond_click.checker <image.jpg>` prints a top-likelihood and the nearest group for any thumbnail. It shows what appeared more often in top thumbnails of the channels we collected; it does not predict views.

**Fake mode.** `run_pipeline.py --fake` makes 120 drawn thumbnails in 3 channels with a planted pattern ("face + text" gets more views, "product" fewer) and runs the whole chain without API key or model downloads. Everything goes to `.fake_run/`; real folders are never touched.

## 3. Settings
All settings (video rules, models, element questions with their exact wording, statistics, the rule for a finding) live in `config.yaml`. The settings of run v1 were published on GitHub (commit `a90101e`) before its data was collected; the first run (13 channels) was frozen the same way locally. A change after that means a new run, reported next to the old one — with one disclosed exception in run v1 (section 4).

## 4. Run v1: two views and one disclosed change
- **Channels:** 37 = 13 channels used while the pipeline was built + 24 new channels, chosen by fixed rules before collection (enough long videos, ≥ 70% device titles, a manual niche check, then the 20% of candidates with the most uniform thumbnails dropped); the rules used counts, titles and thumbnails only, never views (110 names tried → 87 real channels → 31 → 30 → 24).
- **Two views, declared before the run:** primary = all 37 channels; confirmation = the 24 new channels alone. A finding is **confirmed** if it keeps its direction with a 95% bar excluding 0 on the new channels. The models are not refitted for this view: every channel was already scored by a model that never saw it, so the new-channel model score is the average of those channels' AUCs.
- **Minimum share 5% → 2% (disclosed).** A row is compared only if it is present in enough of the compared thumbnails. With 23 visual groups on 6,656 thumbnails, most groups held less than 5%, so 15 of 23 groups could not be tested. The limit was lowered after the first results to 2%, which keeps the same ~50-thumbnail minimum as the first run (5% of ~920 ≈ 46; 2% of 2,678 ≈ 54). Results under both values are reported; the two models on fingerprints do not depend on it; the element-only model was refitted on the new list. Rows that became testable only through this change (g15, g21) are reported as "confirmed after the share fix", which is weaker evidence.
- **Group names** shown in the results were written by hand from the check pages (display only); the SmolVLM2 names are kept next to them.

## 5. Understanding the model
**Phase I — how does it behave (black box)?** Per channel AUC next to the model's own shuffled check; the comparison with both rules and both views; how often the model is right by its confidence (tenths of its score inside each channel); the model's mean score and AUC inside every slice (element yes / no, each group) with a 95% bar over channels; per-channel spread of key rows. A *confident error* is a top thumbnail among the 20% the model ranks lowest in its channel, or a bottom thumbnail among the 20% it ranks highest (about 20% with no signal).

**Phase II — what did it learn?** The first two on channel-centred CLIP fingerprints, the model's own input; occlusion on the image:
| Technique | Method | Question |
|---|---|---|
| Representation map | UMAP of raw vs channel-centred fingerprints; share of each thumbnail's 10 nearest neighbours that come from its own channel | does the input space encode the channel more than top/bottom? |
| Look-alikes, k-nearest neighbours | for each top/bottom thumbnail the 10 most similar top/bottom thumbnails of *other* channels; kNN score = share of top among them; per-channel AUC next to 200 within-channel shuffles; agreement with the model's p_top | is a prediction backed by similar thumbnails that were top elsewhere? |
| Occlusion | the picture (not the black bars) cut into 9 × 5 squares; each square greyed alone (CLIP's mean colour), change of p_top from the model that never saw the channel; then the 1–5 most important squares greyed together next to random squares and a shuffled-label model's squares. Checked first on thumbnails with a red square pasted on purpose (a model of the same type learns to detect it; the map must find it) | which part of a thumbnail moves its score? |
A targets table checks what the techniques say about the Phase I targets (the comparison slice, the Apple group where the model is below chance, the groups with the most confident errors). Charts and tables: `results/run-v1/figures/`, `tables/` (written by `run_explain.py --part publish` and `--part publish-tests`).

Findings, limitations and the list of result files: [results/run-v1/RESULTS.md](../results/run-v1/RESULTS.md).

## 6. How the model is trained and tested
1. **Top and bottom.** For every video: views ÷ the median views of the channel's 20 uploads closest in time (the *views ratio*). Inside each channel the highest 20% are *top*, the lowest 20% *bottom*; the middle 60% are not used to train or test the model.
2. **Fingerprint.** The 320 × 180 thumbnail gets black bars to make it square (nothing is cropped), is resized to 224 × 224 and goes through CLIP ViT-B/32, a frozen image model (we never train it). Out come 512 numbers, scaled to length 1.
3. **Channel centring.** Each channel's average fingerprint (over all its thumbnails, without using any label) is subtracted. This removes the channel's own "house style", which otherwise is the strongest pattern.
4. **The model.** The 512 numbers are standardised, then a logistic regression turns a weighted sum of them into a score from 0 to 1 (top-likelihood). C = 0.1 means strong regularisation: the weights are kept small because there are only 2,678 top/bottom thumbnails for 512 numbers.
5. **Testing on unseen channels (cross-validation by channel).** The 37 channels are split into 5 groups of 7–8 channels. The model learns on 4 groups and scores the 5th; this is repeated 5 times, so every thumbnail is scored exactly once by a model that never saw any thumbnail of its channel.
6. **AUC per channel.** The chance that a random top thumbnail of the channel gets a higher score than a random bottom one (0.5 = coin flip, 1 = perfect), averaged over channels.
7. **Shuffled check.** Top and bottom are shuffled inside each channel and steps 4–6 are repeated, 1,000 times. This shows what "no pattern" looks like; p = share of shuffles at least as good as the real result.
8. **Two comparison models.** The same steps on the element answers only (element-only model) and on fingerprints without centring (raw model).
9. **The top-vs-bottom comparison (no model).** For every element and group: share among a channel's top thumbnails − share among its bottom ones, averaged over channels, with a 95% interval over channels; a shuffle test inside channels (5,000 shuffles) and the Benjamini–Hochberg correction for testing many rows (10%). A *finding* needs q < 0.10 and a 95% interval that excludes 0; rows present in fewer than 2% or more than 95% of the thumbnails are not tested.
10. **Checker.** A final model on all top/bottom thumbnails scores any new thumbnail; a channel that is not in the data is centred with the average over all channels.

## 7. One picture through the model (synthetic example)
A drawn picture (not a real thumbnail) goes through the same steps: fingerprint → centring with the average over all channels → the checker's score (0–100; 50 = no lean) → the nearest visual group → an occlusion map on the same 9 × 5 squares (which part moved the score). Real thumbnails are not shown publicly (section 8). `run_explain.py --part synthetic`.

![Synthetic example: input, score and occlusion map](../results/run-v1/figures/synthetic_example.png)

## 8. Data, privacy and what is published
- **Collected** with the YouTube Data API v3 and our own key: for public videos of the chosen channels, video id, title, upload date, duration, view count and the 320 × 180 thumbnail.
- **Stored only locally** (git-ignored folders) and refreshed or deleted within 30 days, following the storage limits of the [YouTube API Services Developer Policies](https://developers.google.com/youtube/terms/developer-policies) and the [Terms of Service](https://developers.google.com/youtube/terms/api-services-terms-of-service).
- **Never published:** thumbnails, titles, view counts, video ids, per-video tables, channel names or handles. Thumbnails and titles belong to their creators.
- **Published:** code, settings, tests and aggregated results only: averages over channels, counts and per-channel model scores, with channels as `ch01, ch02, …`; charts without thumbnails; synthetic pictures made by the code.
- **To reproduce:** collect the data yourself with your own API key (README).
