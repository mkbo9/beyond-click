"""Visuals and explanations of a finished run (Phase I behaviour, Phase II what the model learned).

Reads the run's files only; writes new files to outputs/<run>/viz/a<N>/ (public/ = aggregated files for the
results folder). Never overwrites a file.

  uv run python run_explain.py --part phase1 --frozen <path>  # V1, V2, V6, V3, V5 (seconds)
  uv run python run_explain.py --part phase2 --into a1        # V7 map, V10 kNN, V8 concepts (~20 min), targets
  uv run python run_explain.py --part publish --sources a2      # chosen public files → results/run-<id>/
  uv run python run_explain.py --part facts                     # round trip, refit check, sizes, timing (~1 min)
  uv run python run_explain.py --part middle                    # middle-thumbnail test (local only)
  uv run python run_explain.py --part planted                   # can occlusion find a square we pasted? (~2 min)
  uv run python run_explain.py --part occlusion                 # occlusion on the picture, deletion steps (~8 min)
  uv run python run_explain.py --part occlusion-figures --sources a3 a2 a1    # clear figures from saved tables
  uv run python run_explain.py --part synthetic                 # drawn input → score → occlusion map (public)
  uv run python run_explain.py --part publish-tests --sources a5  # new test files → results/run-<id>/
  uv run python run_explain.py --fake --first-new 2           # offline test on the fake run (.fake_run/)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # works even if the package isn't installed
from beyond_click import config, m7_explain  # noqa: E402
from beyond_click.store import PipelineMismatch  # noqa: E402

REAL_DEFAULTS = dict(archive="archive/run-v1", phrases="outputs/m4x_clip_scan.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="use the fake run in .fake_run/")
    ap.add_argument("--part", choices=["phase1", "phase2", "all", "fast", "demo", "publish", "facts", "middle", "planted", "occlusion", "occlusion-figures", "synthetic", "publish-tests"], default="all",
                    help="fast = all except the concept directions (V8, ~20 min); demo = prediction demo + V4 only; publish = copy into results/run-<id>/")
    ap.add_argument("--first-new", type=int, default=14, help="alias number of the first new channel (14 = ch14)")
    ap.add_argument("--frozen", default=None, help="compare.csv of the run under the published settings, relative to "
                    "the repo (shown next to the current rule; none = current rule only)")
    ap.add_argument("--archive", default=None, help=f"archived copies of the run files, check only "
                    f"(real run default: {REAL_DEFAULTS['archive']})")
    ap.add_argument("--phrases", default=None, help=f"CSV with a 'phrase' column "
                    f"(real run default: {REAL_DEFAULTS['phrases']})")
    ap.add_argument("--into", default=None, help="existing viz sub-folder to add files to (e.g. a1)")
    ap.add_argument("--sources", nargs="+", help="publish: viz folders to copy from, first match wins (e.g. a3 a1)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--occ-group", type=int, default=9, help="occlusion: extra group set (9 = Apple products in run v1)")
    ap.add_argument("--occ-n", type=int, default=150, help="occlusion: at most this many thumbnails per set")
    ap.add_argument("--occ-grid", default=None, help="occlusion squares on the picture: 9x5 (default, about 25 px) "
                    "or 14x8 (about 16 px)")
    ap.add_argument("--knn-shuffles", type=int, default=200)
    ap.add_argument("--concept-shuffles", type=int, default=200)
    a = ap.parse_args()
    cfg = config.load(fake=a.fake)
    root = cfg["root"]
    for key, value in REAL_DEFAULTS.items():        # the fake run never reads the real run's folders
        if getattr(a, key) is None and not a.fake:
            setattr(a, key, value)
    path = lambda v: root / v if v else None                                     # noqa: E731
    t = time.time()
    try:
        m7_explain.run(cfg, a.part, a.first_new, frozen=path(a.frozen), archive=path(a.archive),
                       phrases=path(a.phrases), into=a.into, k=a.k, knn_shuffles=a.knn_shuffles,
                       concept_shuffles=a.concept_shuffles, sources=a.sources,
                       occ_group=a.occ_group, occ_n=a.occ_n, occ_grid=a.occ_grid)
    except PipelineMismatch as e:
        raise SystemExit(f"STOPPED: {e}")
    print(f"\nDone in {time.time() - t:.1f} s")
