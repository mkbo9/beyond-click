"""Reporting views on a finished run (after M5 + M6). They add outputs only; no setting changes.

  uv run python run_reports.py --part element-model   # element-only model on the elements compare.csv compares
  uv run python run_reports.py --part new-only        # M5 on channels ch14 onward + model view → outputs/<run>/new-only/
  uv run python run_reports.py --part slices          # model behaviour by element / group → outputs/<run>/slices/
  uv run python run_reports.py --fake --first-new 2   # offline test on the fake run (.fake_run/)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # works even if the package isn't installed
from beyond_click import config, reports  # noqa: E402
from beyond_click.store import PipelineMismatch  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="use the fake run in .fake_run/")
    ap.add_argument("--part", choices=["element-model", "new-only", "slices", "all"], default="all")
    ap.add_argument("--first-new", type=int, default=14, help="alias number of the first new channel (14 = ch14)")
    args = ap.parse_args()
    cfg = config.load(fake=args.fake)
    t = time.time()
    try:
        if args.part == "element-model":
            reports.element_model(cfg)
        if args.part in ("new-only", "all"):
            reports.new_only(cfg, args.first_new)
        if args.part in ("slices", "all"):
            print("\n== Phase I slices ==")
            reports.slices(cfg, args.first_new)
    except PipelineMismatch as e:
        raise SystemExit(f"STOPPED: {e}")
    print(f"\nDone in {time.time() - t:.1f} s")
