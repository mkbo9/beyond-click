# contrib

Optional extras by contributors. Not part of the pipeline; nothing here changes the
results in `results/`.

## group_fit.py

Looks inside the image model (CLIP) and at how well thumbnails fit their groups:
- first-layer filters, positional-embedding similarity, and selected inner blocks on one thumbnail
- the group map with weakly grouped thumbnails (membership ≤ 0.1) circled, and the weakest ones
  next to their group leader and their nearest neighbour

How to run (from the project root, after a run up to M3):

    uv run python contrib/group_fit.py --root . --run v1 --video_id=<a thumbnail id in data/raw>

Pictures go to `outputs/run-<id>/contrib/` (git-ignored; some show real thumbnails, keep them
local). Background and reading notes: `CONSIDERATIONS.md`.
