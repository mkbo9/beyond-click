"""SmolVLM2 labeller: yes/no questions per thumbnail, read as a probability (no text is written).

Method (one question per prompt, all questions of one thumbnail in one batch):
    p_yes = P(next word is "yes") / (P("yes") + P("no"))   → yes if p_yes > 0.5 (no tuned cut)
The model runs in bfloat16 on the GPU, but the last step (hidden state → yes/no scores) is done in
float32: in bfloat16 the scores are rounded to steps of 0.125, so many answers became exactly 0.5 (a tie,
counted as "no") and p_yes could only take a few values.
Thumbnails are padded to a square and shown as one 384-px patch (few image tokens, fast).

Cache (resumable): data/processed/vlm_answers.csv, one row per video_id + element + question code
(`qcode` = short hash of model + image size + question text). Rows are added every SAVE_EVERY thumbnails,
so a stopped run continues where it ended; a changed question is asked again, others are reused.
Fake mode uses simulated answers (no model needed).
"""
import hashlib
import time

import numpy as np
import pandas as pd
from PIL import Image

from .config import abs_path, pick_device

SAVE_EVERY = 25          # thumbnails between two saves of the cache
METHOD = "yes-no-head-fp32"   # part of qcode: answers of an older method are asked again
CACHE = "vlm_answers.csv"


def qcode(cfg, question: str) -> str:
    """Changes when the model, the image size or the question text changes (→ the answer is asked again)."""
    text = f"{cfg['vlm_model']}|{cfg['vlm_image_edge']}|{cfg['vlm_image_splitting']}|{METHOD}|{question}"
    return hashlib.sha256(text.encode()).hexdigest()[:10]


class SmolVLM2:
    """SmolVLM2 on the configured device: bf16 on xpu/cuda, float32 on cpu."""

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        torch.set_num_threads(4)                                # cap CPU threads (the GPU does the heavy work)
        self.device = pick_device(cfg)
        self.dtype = torch.bfloat16 if self.device in ("xpu", "cuda") else torch.float32
        local = cfg["root"] / str(cfg.get("vlm_local_dir") or "models/smolvlm2")
        self.source = str(local) if (local / "config.json").exists() else cfg["vlm_model"]   # local copy first
        self.processor = AutoProcessor.from_pretrained(
            self.source, size={"longest_edge": cfg["vlm_image_edge"]},
            do_image_splitting=cfg["vlm_image_splitting"])        # one patch per image
        model = AutoModelForImageTextToText.from_pretrained(self.source, dtype=self.dtype)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.yes_ids, self.no_ids = self._yes_no_ids()
        # keep the input of the output layer (last hidden state) to compute the yes/no scores in float32
        self.head = self.model.get_output_embeddings()
        self._hidden = {}
        self.head.register_forward_hook(lambda mod, args, out: self._hidden.__setitem__("h", args[0][:, -1, :]))
        print(f"  SmolVLM2 loaded from {'local folder' if self.source == str(local) else 'Hugging Face'} "
              f"on {self.device} ({str(self.dtype).replace('torch.', '')})")

    def _yes_no_ids(self):
        """Token ids of 'yes' / 'no' spellings that are one token (with and without a leading space)."""
        tok = self.processor.tokenizer
        ids = {}
        for word in ("yes", "no"):
            found = set()
            for w in (word, word.capitalize(), " " + word, " " + word.capitalize()):
                t = tok.encode(w, add_special_tokens=False)
                if len(t) == 1:
                    found.add(t[0])
            ids[word] = sorted(found)
        return ids["yes"], ids["no"]

    def _inputs(self, texts, images):
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        return {k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inputs.items()}                     # pixels in the model's dtype, token ids stay integers

    def yes_prob(self, image: Image.Image, questions: dict) -> dict:
        """{element: question} → {element: p_yes 0-1} for one thumbnail (all questions in one batch)."""
        from .m3_group import pad_square
        torch = self.torch
        img = pad_square(image.convert("RGB"))
        texts = [self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{q} Answer with yes or no."}]}],
            add_generation_prompt=True) for q in questions.values()]
        self.processor.tokenizer.padding_side = "left"          # last position = last real token of every prompt
        inputs = self._inputs(texts, [[img]] * len(texts))
        with torch.no_grad():
            self.model(**inputs)                                # fills self._hidden["h"] (last position)
            h = self._hidden.pop("h").float()                   # [questions × hidden size]
            ids = self.yes_ids + self.no_ids
            z = h @ self.head.weight[ids].float().T             # yes/no scores in float32 (no rounding ties)
            if getattr(self.head, "bias", None) is not None:
                z = z + self.head.bias[ids].float()
        n_yes = len(self.yes_ids)
        yes = torch.logsumexp(z[:, :n_yes], -1)                 # the softmax denominator cancels in yes − no
        no = torch.logsumexp(z[:, n_yes:], -1)
        p = torch.sigmoid(yes - no).cpu().numpy()               # yes vs no only, other words ignored
        return dict(zip(questions, p.round(4).tolist()))

    def name_group(self, images: list, cfg) -> tuple[str, list]:
        """Group name in two steps: one sentence per thumbnail, then a short name from those sentences (text only).

        → (name, descriptions). If the text step fails, the name is the start of the first description.
        """
        descs = [self.describe([img], cfg["vlm_describe_prompt"], max_new_tokens=40) for img in images]
        listing = "\n".join(f"- {d}" for d in descs)
        try:
            name = self.text_answer(cfg["vlm_prompt"].format(descriptions=listing),
                                    max_new_tokens=int(cfg.get("vlm_name_tokens", 16)))
        except Exception as e:                                  # display only: never stop the run for a name
            print(f"  group name from descriptions failed ({type(e).__name__}): using the first description")
            name = " ".join(descs[0].split()[:8])
        return name, descs

    def text_answer(self, prompt: str, max_new_tokens: int = 16) -> str:
        """Answer to a text-only prompt (no image). Greedy = same answer every run."""
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        text = self.processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip().split("\n")[0]
        return text.strip().strip(".").strip('"')

    def describe(self, images: list, prompt: str, max_new_tokens: int = 30) -> str:
        """Short text about one or more images (group names). Greedy = same answer every run."""
        from .m3_group import pad_square
        messages = [{"role": "user", "content": [{"type": "image"}] * len(images) + [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._inputs([text], [[pad_square(i.convert("RGB")) for i in images]])
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        text = self.processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip().split("\n")[0]
        return text.strip().strip(".").strip('"')


class FakeVLM:
    """Simulated answers for fake runs: 'yes' is likely where the drawn style shows the element."""
    TRUTH = {"face": "face_text", "big_text": "face_text", "smiling": "face_text",
             "product_in_hand": "product", "several_products": "open_box"}
    device, source = "fake", "fake"

    def __init__(self, styles: pd.Series, seed: int):
        self.styles, self.seed = styles, seed

    def yes_prob(self, image, questions, video_id=None) -> dict:
        rng = np.random.default_rng([self.seed, int(hashlib.md5(str(video_id).encode()).hexdigest()[:8], 16)])
        style = self.styles.get(video_id, "")
        return {e: round(float(np.clip((0.75 if self.TRUTH.get(e) == style else 0.0) + rng.uniform(0, 0.35), 0, 1)), 4)
                for e in questions}

    def describe(self, images, prompt, max_new_tokens=30) -> str:
        return "fake group name"


def _load_cache(path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype={"video_id": str, "element": str, "qcode": str})
    return pd.DataFrame(columns=["video_id", "element", "qcode", "p_yes"])


def answers(cfg, df: pd.DataFrame, vlm_factory) -> pd.DataFrame:
    """p_yes for every thumbnail of df and every question in config → table [rows of df × questions].

    vlm_factory() returns the model; it is called only if some answers are not in the cache yet.
    """
    questions = {e: q for e, q in cfg["elements"].items() if cfg["element_kind"][e] == "question"}
    codes = {e: qcode(cfg, q) for e, q in questions.items()}
    path = cfg["processed"] / CACHE
    cache = _load_cache(path)
    have = set(zip(cache.video_id, cache.element, cache.qcode))
    ids = df.video_id.astype(str).tolist()
    paths = dict(zip(ids, df.thumb_path))
    todo = [(v, {e: q for e, q in questions.items() if (v, e, codes[e]) not in have}) for v in ids]
    todo = [(v, qs) for v, qs in todo if qs]
    print(f"  labeller SmolVLM2: {len(questions)} questions · {len(ids) - len(todo)} of {len(ids)} thumbnails "
          f"already answered (cache {path.name}) · {len(todo)} to do")
    failed = []
    if todo:
        vlm = vlm_factory()
        fake = isinstance(vlm, FakeVLM)
        buffer, t0, done = [], time.perf_counter(), 0
        write_header = not path.exists()

        def save():
            nonlocal buffer, write_header
            if buffer:
                pd.DataFrame(buffer).to_csv(path, mode="a", header=write_header, index=False)   # append only
                buffer, write_header = [], False

        try:
            for v, qs in todo:
                try:
                    img = Image.open(abs_path(cfg, paths[v]))
                    p = vlm.yes_prob(img, qs, video_id=v) if fake else vlm.yes_prob(img, qs)
                except Exception as e:                          # one bad image must not stop a long unattended run
                    failed.append(v)
                    print(f"  WARNING: {v} failed ({type(e).__name__}: {e})")
                    continue
                buffer += [dict(video_id=v, element=e, qcode=codes[e], p_yes=p[e]) for e in qs]
                done += 1
                if done % SAVE_EVERY == 0:
                    save()
                if done % 100 == 0 or done == len(todo):
                    s = (time.perf_counter() - t0) / done
                    print(f"  {done}/{len(todo)} thumbnails · {s:.2f} s per thumbnail · "
                          f"about {s * (len(todo) - done) / 60:.0f} min left", flush=True)
        finally:
            save()                                              # also on Ctrl+C: nothing answered is lost
        if done:
            print(f"  labeller speed: {(time.perf_counter() - t0) / done:.2f} s per thumbnail "
                  f"({len(questions)} questions, device {vlm.device})")
        cache = _load_cache(path)
    if failed:
        raise SystemExit(f"{len(failed)} thumbnails failed (e.g. {failed[0]}). The other answers are saved: "
                         "re-run --from m4 to try them again.")
    cache = cache.drop_duplicates(["video_id", "element", "qcode"], keep="last")
    wide = {}
    for e, code in codes.items():
        s = cache[(cache.element == e) & (cache.qcode == code)].set_index("video_id").p_yes
        wide[e] = s.reindex(ids).astype(float).to_numpy()
    return pd.DataFrame(wide)
