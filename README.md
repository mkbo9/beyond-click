# Beyond Click

**Which thumbnail styles and elements appear more often in a channel's top videos than in its bottom ones?**
A small research pipeline that compares each channel's top and bottom videos by their thumbnails, and tests the patterns with a model on channels it has never seen. Stage 1: thumbnails of consumer tech review channels. Works with the YouTube Data API.

![Beyond Click: dataset, models and analysis](docs/images/overview.png)

## What it does
- **Task:** within each channel, tell its **top 20%** of videos from its **bottom 20%** (views relative to the channel's usual views) from the thumbnail alone, and find which styles and elements appear more often in the top ones. Every video is compared only with videos of its own channel.
- **Models:** **CLIP ViT-B/32** (OpenCLIP, frozen) turns each thumbnail into 512 numbers; a **logistic regression** on these (each channel's average look removed) is tested only on channels it never saw. **SmolVLM2-2.2B** answers yes/no questions per thumbnail (face, big text, two products side by side, …). Every model has its own shuffled-label check.
- **Dataset (built by the pipeline):** long videos (no Shorts or live streams), 6–36 months old, up to 200 per channel. Run v1: 37 channels, 6,656 thumbnails, 24 of the channels never used during development. No data is stored in this repository.
- **One picture through the model:** a drawn example (no real thumbnail) shows the input, the model's score and which part of the picture moved it: [OVERVIEW, section 7](docs/OVERVIEW.md#7-one-picture-through-the-model-synthetic-example).

## Key results (run v1)
In 37 tech-review channels, thumbnails of a channel's top videos more often show **two products side by side** (+8.8 points) and are **more colourful** (+6.8); both patterns hold on 24 channels never used during development. Faces, big text and a product in hand show no consistent difference. A model that sees only the thumbnail tells top from bottom on unseen channels better than chance, but weakly (AUC 0.596; shuffled check 0.500).

All findings, charts and limitations: **[results/run-v1/RESULTS.md](results/run-v1/RESULTS.md)**. How the pipeline works: **[docs/OVERVIEW.md](docs/OVERVIEW.md)**.

## Quick start (fake demo, no API key)
Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The fake demo uses drawn test pictures with made-up views and a planted pattern; no API key, no model downloads (about 1 minute).
```bash
uv sync
uv run python run_pipeline.py --fake
uv run pytest
```
Results go to the hidden folder `.fake_run/outputs/` (`summary.md`; `compare.html`, `model.html`, `map.html` open in a browser; every page is marked FAKE DATA). The demo should find the planted pattern ("face + text" more often in top thumbnails).

## Run on real data (your own API key)
1. Get a YouTube Data API v3 key (Google Cloud console) and put it in `.env`:
   ```bash
   cp .env.example .env          # then write your key after YOUTUBE_API_KEY=
   ```
2. List the channels (at least 3; each needs 30+ eligible videos):
   ```bash
   cp channels.local.example.yaml channels.local.yaml   # then replace the placeholders with @handles
   ```
   Both files are git-ignored. All settings are in `config.yaml`.
3. Run up to M4, look at the blind check pages in `outputs/` (top/bottom hidden), then run the comparison:
   ```bash
   uv run python run_pipeline.py --until m4
   uv run python run_pipeline.py --from m5
   ```
4. Optional reporting and charts (new-channels view, model behaviour, map, look-alikes, occlusion):
   ```bash
   uv run python run_reports.py
   uv run python run_explain.py --part fast              # charts → outputs/<run>/viz/a<N>/
   uv run python run_explain.py --part publish --sources a1   # aggregated public files → results/<run>/
   uv run python run_explain.py --part planted           # occlusion check on a pasted square
   uv run python run_explain.py --part occlusion         # occlusion maps (uses the newest planted check)
   uv run python run_explain.py --part occlusion-figures --sources a3 a2   # charts from the saved tables
   uv run python run_explain.py --part publish-tests --sources a4 a3       # occlusion files → results/<run>/
   ```
The first real run downloads CLIP ViT-B/32 (~0.6 GB) and SmolVLM2-2.2B (~4.5 GB). The labeller needs about 1–1.5 s per thumbnail on a laptop GPU; a CPU works but is much slower. The install is set up for Intel GPUs on Linux (`device: auto` uses an Intel GPU if present, else an NVIDIA GPU, else the CPU); tested on Linux only.

## Repository layout
| Path | What |
|---|---|
| `run_pipeline.py` | runs M1 → M7 (`--fake`, `--from`, `--until`) |
| `run_reports.py`, `run_explain.py` | reporting views and charts on a finished run |
| `src/beyond_click/` | the pipeline modules (`m1_collect` … `m7_show`), reporting (`reports`, `m7_explain`), `labeller`, `checker` (score one thumbnail), helpers |
| `config.yaml` | all settings; placeholder channels only |
| `results/run-v1/` | `RESULTS.md` (findings), `figures/` (PNG), `tables/` (CSV); aggregated only |
| `docs/` | `OVERVIEW.md` (how it works), images |
| `tests/`, `smoke/` | pytest suite (offline); setup checks |
| `ai-interactions/`, `human-only/`, `team-info.json`, `workload.json`, `ai_reflection_midpoint.md` | course files |
| local only (git-ignored) | `data/`, `outputs/`, `models/`, `logs/`, `.fake_run/`, `.env`, `channels.local.yaml` |

## Data note
The repository contains code, settings, tests and aggregated results only: no thumbnails, titles, view counts, channel handles or per-video files. Thumbnails and titles belong to their creators, and the YouTube API Services terms limit how long API data may be stored and who may see it. Channels appear as `ch01, ch02, …` in public results. To reproduce, collect the data with your own API key.
Details: [OVERVIEW.md, section 8](docs/OVERVIEW.md#8-data-privacy-and-what-is-published).

## Contributing
- Never commit data or anything derived per video: `data/`, `outputs/`, `models/`, `logs/`, `.fake_run/`, thumbnails, titles, view counts, video ids, channel handles, `.env`, `channels.local.yaml` (most are git-ignored).
- Public results are aggregated only, with channels as `ch01, ch02, …`.
- All settings live in `config.yaml`. Change them before a run; a change after seeing results means a new run, reported next to the old one.
- Before a pull request: `uv run python run_pipeline.py --fake` and `uv run pytest` must pass.
- Work on a branch and open a pull request; add files by name, not with `git add -A`.
- Wording: "appears more often in top thumbnails", never "causes".
- No "YouTube" or "yt" in file, folder or package names (YouTube branding rules).

## License
Code: MIT License (see [LICENSE](LICENSE)). Data, thumbnails and titles are not part of this repository and not covered by the license.
