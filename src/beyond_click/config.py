"""Load config.yaml and give every step the same paths and settings.

File locations follow docs/INTERFACES.md. Paths stored inside CSV files are relative
(e.g. data/raw/abc.jpg), so the repo can move.

Safety rule: a FAKE run never touches real data. In fake mode every data/output folder
lives under the hidden folder .fake_run/ (git-ignored); real runs use the repo folders.

Run folders: `run_id` in config.yaml keeps the results of different runs apart. run_id v0 = the original
folders (data/interim, data/processed, models, outputs); any other id adds a sub-folder run-<id>/ to each of
them, so a new run never overwrites an older one. Thumbnails (data/raw) and logs are shared.

Elements: cfg["elements"] = element name → what it means (question, CLIP phrase pair or measured feature),
in the order: labeller elements, then measured features. cfg["element_kind"] = name → question / clip / measured.

Channel handles: config.yaml (in git, public) holds placeholders only. Real @handles live in
the git-ignored file channels.local.yaml; if it exists, its `channels` list replaces the one
in config.yaml (real mode only; fake mode ignores it).
"""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]       # repo root: src/beyond_click/config.py → ../../
LOCAL_CHANNELS = ROOT / "channels.local.yaml"    # real handles, git-ignored, never pushed
PLACEHOLDER = "@REPLACE_ME"                      # config.yaml keeps only @REPLACE_ME_1..3


def load(path: str | Path = ROOT / "config.yaml", fake: bool = False,
         local_path: str | Path = LOCAL_CHANNELS) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if fake:
        cfg["mode"] = "fake"
    cfg["channels_source"] = "config.yaml"
    local = Path(local_path)
    if cfg["mode"] != "fake" and local.exists():          # fake mode never reads real handles
        data = yaml.safe_load(local.read_text()) or {}
        channels = data.get("channels") if isinstance(data, dict) else None
        if not isinstance(channels, list) or not channels:
            raise SystemExit(f"{local.name} has no 'channels:' list. See channels.local.example.yaml.")
        cfg["channels"] = [str(h).strip() for h in channels]   # replaces the placeholder list
        cfg["channels_source"] = local.name
    cfg["root"] = ROOT
    # fake runs get their own base folder, so they can never overwrite or mix with real data
    base = ROOT / ".fake_run" if cfg["mode"] == "fake" else ROOT
    cfg["base"] = base
    run_id = str(cfg.get("run_id") or "v0")
    cfg["run_id"] = run_id
    sub = "" if run_id == "v0" else f"run-{run_id}"   # v0 keeps the original folders (never overwritten by a new run)
    cfg["thumbs"] = base / "data" / "raw"            # M1 thumbnail images (<video_id>.jpg), shared by all runs
    cfg["interim"] = base / "data" / "interim" / sub      # videos.csv, labeled.csv
    cfg["processed"] = base / "data" / "processed" / sub  # fingerprints, groups, names, elements, predictions
    cfg["models"] = base / "models" / sub                 # saved model for the checker
    cfg["out"] = base / "outputs" / sub                   # charts, compare.csv, summary.md
    cfg["logs"] = base / "logs"                      # collect log, shared
    for key in ("thumbs", "interim", "processed", "models", "out", "logs"):
        cfg[key].mkdir(parents=True, exist_ok=True)
    set_elements(cfg)
    return cfg


MEASURED = {   # measured features: computed from the pixels in measured.py
    "colourfulness": "measured: colourfulness (Hasler-Suesstrunk) above the channel's median",
    "brightness": "measured: mean brightness above the channel's median",
    "contrast": "measured: brightness spread (RMS contrast) above the channel's median",
    "clutter": "measured: share of edge pixels above the channel's median",
}


def set_elements(cfg: dict) -> dict:
    """Fill cfg["elements"] and cfg["element_kind"] from labeller + questions / clip_elements + measured.

    Call again after changing `labeller`, `questions`, `clip_elements` or `measured` in a loaded cfg.
    """
    labeller = cfg.get("labeller", "clip")
    if labeller == "smolvlm2":
        own = {k: str(v) for k, v in (cfg.get("questions") or {}).items()}
        kind = "question"
    elif labeller == "clip":
        own = dict(cfg.get("clip_elements") or cfg.get("elements") or {})
        kind = "clip"
    else:
        raise SystemExit(f"labeller: {labeller} in config.yaml. Use smolvlm2 or clip.")
    unknown = [m for m in cfg.get("measured") or [] if m not in MEASURED]
    if unknown:
        raise SystemExit(f"measured: unknown feature(s) {unknown}. Known: {list(MEASURED)}")
    both = set(own) & set(cfg.get("measured") or [])
    if both:
        raise SystemExit(f"{sorted(both)} is both a labeller element and a measured feature: rename one.")
    cfg["elements"] = {**own, **{m: MEASURED[m] for m in cfg.get("measured") or []}}
    cfg["element_kind"] = {**{e: kind for e in own}, **{m: "measured" for m in cfg.get("measured") or []}}
    return cfg


def require_real_channels(cfg: dict) -> list[str]:
    """Stop a real run that still has placeholder channels (used by M1 and smoke/t1_api.py)."""
    chans = [str(h) for h in (cfg.get("channels") or [])]
    if not chans or any(PLACEHOLDER in h for h in chans):
        raise SystemExit("No real channels set. Run: cp channels.local.example.yaml channels.local.yaml\n"
                         "and put your @handles into channels.local.yaml (git-ignored). "
                         "Do NOT put real handles into config.yaml: it is in the public repo.")
    wrong = [h for h in chans if not h.startswith("@")]
    if wrong:
        raise SystemExit(f"Channel handles must start with @ ({cfg.get('channels_source')}): {wrong}")
    return chans


def abs_path(cfg: dict, rel: str) -> Path:
    """Turn a relative path from a CSV into a full path."""
    return cfg["base"] / rel


def rel_path(cfg: dict, p: Path) -> str:
    """Turn a full path into a relative path for storing in a CSV."""
    return str(Path(p).resolve().relative_to(cfg["base"].resolve()))


def pick_device(cfg: dict) -> str:
    """config 'device': cpu (default) | xpu (Intel GPU) | cuda (NVIDIA GPU) | auto (best available)."""
    want = cfg.get("device", "cpu")
    if want == "cpu":
        return "cpu"
    import torch
    xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    cuda = torch.cuda.is_available()
    if want == "auto":
        return "xpu" if xpu else ("cuda" if cuda else "cpu")
    if (want == "xpu" and not xpu) or (want == "cuda" and not cuda):   # clear message instead of a late crash
        raise SystemExit(f"device: {want} is set in config.yaml, but torch cannot use it here. Set device: cpu.")
    return want