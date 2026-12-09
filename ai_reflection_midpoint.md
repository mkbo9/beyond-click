
<!-- ai_reflection_midpoint.md (repository root) -->

# AI Reflection: Midpoint

**AI-aided pair:** Mikhail B (k12342321) github: mkbo9  & Friend First Friend Last (k11111111)

## Experience with GenAI



#  Phase I


*First written at the midpoint and updated at the end of Phase I. At the midpoint the dataset was not finished and no analysis was shown yet; this version covers the finished Phase I. The full record of prompts, decisions and failures is in [`ai-interactions/`](ai-interactions/ai-interactions.md).*

## What Phase I is about
- **Task:** inside each channel, tell its top 20% videos from its bottom 20% from the thumbnail alone (views relative to the channel's usual views). Consumer tech review channels.
- **Models:** CLIP ViT-B/32 image fingerprints + a logistic regression, always tested on channels it never saw; SmolVLM2-2.2B marks thumbnail elements (face, big text, two products side by side, …).
- **Behaviour found:**
  - The model separates top from bottom above chance, but weakly: AUC 0.596 (chance 0.5; 0.593 on 24 new channels).
  - When it is confident it is right more often: among its 10% most top-like thumbnails 62% are really top.
  - It gives higher scores to the same cues the comparison found (two products side by side, colourful thumbnails).
  - Its lowest score is in the Apple-products group (AUC 0.38), but measured on only 4 channels, so not a reliable failure.
- Results: [`results/run-v1/RESULTS.md`](results/run-v1/RESULTS.md).

## How the dataset was built
I built the dataset myself with the AI, step by step:
1. **Channels chosen without looking at success.** Fixed rules before any data: enough long videos, at least 70% device titles, my own niche check of each channel, then drop the 20% with the most uniform thumbnails. No view counts were used. 110 names → 87 real channels → 31 → 30 → 24 new channels, plus the 13 channels used while building = 37.
2. **Videos.** Long videos only (≥ 181 s, no Shorts, live streams or premieres), 6–36 months old, up to 200 per channel.
3. **Top and bottom.** Views ÷ the median views of the channel's 20 uploads closest in time; top and bottom 20% per channel.
4. **Result:** 6,656 thumbnails; 1,339 top and 1,339 bottom are compared, the middle is not used for training or testing.

![How the dataset was built](results/run-v1/figures/dataset_funnel.png)

## What went well
- **The AI checked its own plan.** An audit of the first plan and code found a silent bug: image features were matched to videos by row order only. Reordering the table dropped the test AUC from 0.63 to 0.37 with no error. Files are now matched by video id.
- **Simulations before real data.** A simulation showed that the planned "95%" error bars covered only 73–89% with few channels, so we switched to a better interval before any real result.
- **Fake data first.** A synthetic-data run tests the whole pipeline without an API key or model downloads.
- **Every model has its own shuffled check.** Labels shuffled inside each channel give AUC ≈ 0.5, as they should, so a real result can be told from noise.
- **Blind check pages.** Element labels and groups were checked on pages that hide top/bottom, so the checks could not be steered by results.
- **Shared project documents** (plan, decisions, progress) keep separate chats consistent.

## What was harder
- **A very long chat became unreliable**, so I split the work into short chats with fixed rules and written handovers.
- **The AI optimised for speed and moved work onto me.** It postponed the automatic labeller; the result was 200 yes/no cells to label by hand. I called this a poor pipeline step and asked for a redesign: an automatic labeller, with a small hand sample only to check it.
- **Confident claims without a check.** The AI said an element-only model "found something", but that model had no shuffled check of its own. The claim was withdrawn; since then every model gets its own check.
- **Hidden technical details.** My question about strange labeller scores showed a rounding bug: the scores moved in steps of 0.125. One-line fix.
- **Hand-picked elements were not enough.** I asked that the pipeline itself proposes which elements to test, instead of a fixed list.
- **File safety.** An AI-written step deleted whole data folders and lost my hand-checked labels. After that I asked for strict rules: verified backup and exact file list before any delete.
- **Wrong assumptions and short explanations.** I had to ask for explicit reasons and check every file before pushing.

## How my way of working changed
- From one long chat to a planning chat + short work chats, with project documents as memory.
- I run every command myself and approve every file before it goes public.
- Settings are published before the final run; any later change is disclosed and both results are reported.
- I trust a result only after its check passed: shuffled labels, new channels, blind pages.
