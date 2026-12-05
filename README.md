# Beyond Click

**Which thumbnail styles and elements appear more often in a channel's top videos than in its bottom ones?**
A small research pipeline that compares each channel's top and bottom videos by their thumbnails, and tests the patterns with a model on channels it has never seen. Stage 1: thumbnails of consumer tech review channels. Works with the YouTube Data API.

![Beyond Click: dataset, models and analysis](docs/images/overview.png)

## Why
Thumbnail advice is everywhere ("show a face", "use big text", "bright colours"), but it is rarely tested fairly. Channels differ in size, topic and style, so a pattern that looks good across channels may only reflect which channels are big. Here every video is compared **only with videos of its own channel**, and every claim must pass two checks: a statistical test and a model tested on unseen channels.

## Task
Binary classification within each channel: does a thumbnail belong to the channel's **top 20%** or **bottom 20%** of videos, measured by views relative to the channel's usual views? Next to the model, we describe recurring thumbnail styles (visual groups) and elements (face, big text, …) and compare how often they appear among top vs bottom thumbnails.

## Models
| Role | Model |
|---|---|
| Model under study | **CLIP ViT-B/32** image encoder (OpenCLIP, `laion2b_s34b_b79k`, frozen) → 512-number fingerprint per thumbnail, + a **logistic regression** head (scikit-learn, C = 0.1) on channel-centred fingerprints; always tested on channels it never saw (5-fold, split by channel; score = AUC per channel, averaged) |
| Element labeller | **SmolVLM2-2.2B-Instruct** answers one yes/no question per element (yes if P(yes) / (P(yes) + P(no)) > 0.5; no tuned cut) and names the visual groups |
| Checks | every model has its own shuffled-label check (labels shuffled within each channel, 1,000 times) |

## Dataset (built by us)
There is no public dataset for this question, so the pipeline builds one (M1–M2):
- **Videos:** long videos (≥ 181 s, no live streams, premieres or Shorts), 6–36 months old, up to 200 per channel, one niche (consumer tech review / unboxing).
- **Label:** views ÷ median views of the channel's 20 uploads closest in time → top 20% / bottom 20% per channel; the middle is not compared.
- **Size:** a first run used 13 channels (2,302 thumbnails); the full run aims at about 35 channels, collected after the analysis rules were frozen.
- No data is stored in this repository (see [Data note](#data-note)).

## Quick start (fake demo, no API key)
Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The fake demo uses drawn test pictures with made-up views and a planted pattern; it needs no API key and no model downloads (about 1 minute).
```bash
uv sync
uv run python run_pipeline.py --fake
uv run pytest
```
Results go to the hidden folder `.fake_run/outputs/` (`summary.md`, and `compare.html`, `model.html`, `map.html` to open in a browser; every page is marked FAKE DATA). The demo should find the planted pattern ("face + text" more often in top thumbnails).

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
The first real run downloads CLIP ViT-B/32 (~0.6 GB) and SmolVLM2-2.2B (~4.5 GB). The labeller needs about 1–1.5 s per thumbnail on a laptop GPU; a CPU works but is much slower. The install is set up for Intel GPUs on Linux (`device: auto` uses an Intel GPU if present, else an NVIDIA GPU, else the CPU); tested on Linux only.

## Status
- The pipeline runs end to end (fake demo and real data); a first run on 13 channels was used to build and test it.
- Next: the full run on about 35 channels and the analysis shown in the image above (how the model behaves, what it learned). Its settings are frozen at the git tag `analysis-v1` before the data is collected; a pattern counts as confirmed only if it also holds on channels that were not used to design the questions.
- Results will be added here after the full run. How the pipeline works: [docs/OVERVIEW.md](docs/OVERVIEW.md).

## Limitations
- Association only, never cause; topic, title and upload timing also affect views.
- Visual groups mostly follow product type, and some groups are one channel's style, so a group difference may be the topic, not the design.
- One niche; with about 35 channels only differences of roughly 4–7 percentage points can be shown.
- The element labeller makes mistakes: it misses many small faces (face differences are underestimated); its accuracy is measured for 3 elements only, on 40 thumbnails checked by hand.
- The model score (p_top) ranks thumbnails within a channel; it is not a calibrated probability.
- Thumbnails can change after upload; the pipeline sees the current one.

## Data note
The repository contains code, settings, tests and (later) aggregated results only: no thumbnails, titles, view counts, channel handles or per-video files. Thumbnails and titles belong to their creators, and the YouTube API Services terms limit how long API data may be stored and who may see it. Channels appear as `ch01, ch02, …` in public results. To reproduce, collect the data with your own API key.

## Repository layout
| Path | What |
|---|---|
| `run_pipeline.py` | runs M1 → M7 (`--fake`, `--from`, `--until`) |
| `src/beyond_click/` | the modules `m1_collect` … `m7_show`, `labeller` (SmolVLM2), `measured` (image features), `checker` (score one thumbnail), `config`, `store`, `fake_data` |
| `config.yaml` | all settings (frozen per run); placeholder channels only |
| `channels.local.example.yaml`, `.env.example` | templates for your channel list and API key |
| `tests/` | pytest suite (runs offline) |
| `smoke/` | environment and API checks used during setup |
| `docs/OVERVIEW.md`, `docs/images/` | how the pipeline works; images |
| `ai-interactions/` | record of how AI assistance was used |
| `human-only/` | part written without generative AI (for comparison) |
| `team-info.json`, `workload.json`, `ai_reflection_midpoint.md` | course files |
| local only (git-ignored) | `data/`, `outputs/`, `models/`, `logs/`, `.fake_run/`, `.env`, `channels.local.yaml` |

## License
Code: MIT License (see [LICENSE](LICENSE)). Data, thumbnails and titles are not part of this repository and not covered by the license.
