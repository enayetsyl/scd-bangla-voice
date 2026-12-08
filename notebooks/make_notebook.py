"""Builds finetune_indicf5_kaggle.ipynb from the cells below.
Edit the cells here, then run:  python notebooks/make_notebook.py

Written against AI4Bharat/IndicF5 (GitHub main, checked 2026-12-08). That fork differs
from upstream F5-TTS: finetune_cli needs --ckpt_dir/--data_dir and ignores --pretrain
(training starts from a .pt already in ckpt_dir); the trainer's resume path has
`step = checkpoint["step"]` commented out (patched below); prepare_csv_wavs asserts a
hard-coded vocab path (overridden below); load_model() does not load weights
(load_checkpoint() does).
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# SCD Bangla voice: fine-tune IndicF5 on Nushan's recordings (Kaggle)

**Before the first run**
1. *Settings → Accelerator →* **GPU T4 x2** (P100 also works). *Settings → Internet →* **On** (needs a phone-verified Kaggle account).
2. *Add-ons → Secrets →* add **`HF_TOKEN`** = your Hugging Face **write** token, and switch it on for this notebook.
3. On huggingface.co open `ai4bharat/IndicF5` once and click **Agree and access repository**.
4. Put your Hugging Face username in `HF_USER` below.

**Each run:** *Run All.* It resumes from the last checkpoint in your **private** model repo, trains until
`MAX_HOURS`, uploads the checkpoint, and reads a test passage in the new voice. Run it again in the next
session to continue. Recordings and the model stay in private Hugging Face repos.
""")

code(r"""
# ---- settings -------------------------------------------------------------
HF_USER        = "CHANGE-ME"                          # your Hugging Face username
DATASET_REPO   = f"{HF_USER}/scd-bangla-voice-data"   # private, filled by scripts/upload_dataset.py
MODEL_REPO     = f"{HF_USER}/scd-bangla-voice-model"  # private, created here
DATASET_NAME   = "scd_nushan"
MAX_HOURS      = 10.5        # Kaggle ends a session at 12 h; leave time to upload
UPLOAD_EVERY_MIN = 60        # push model_last.pt to HF this often while training

# training knobs (one T4, 16 GB)
LEARNING_RATE  = 1e-5
BATCH_FRAMES   = 2000        # IndicF5's own note: 2000 for a 16 GB GPU; lower to 1600 on out-of-memory
GRAD_ACCUM     = 2
EPOCHS         = 300         # the time limit usually stops first; progress is kept
WARMUP         = 300
SAVE_EVERY     = 100000      # numbered checkpoints off (disk); model_last.pt is what we keep
LAST_EVERY     = 500         # write model_last.pt every N updates
MIXED_PRECISION = "fp16"     # T4 has no bf16; set "no" if the loss turns into nan

TEST_TEXT = ("ও এখনো তোয়ালেটা ছাড়েনি? সামি বেড়ার জালে নাক ঠেকিয়ে জিজ্ঞেস করল। "
             "ছাড়বে না, রাইয়ান আস্তে বলল। ওর কাছে ওটাই মা। "
             "শনিবারের সকাল। চিড়িয়াখানার ক্লিনিকের পেছনে কমলার ঘেরাটা এখন একটা ছোট্ট বনের মতো সাজানো।")
assert HF_USER != "CHANGE-ME", "Set HF_USER first"
""")

code(r"""
import os, sys, time, subprocess, glob, pathlib
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
T0 = time.time()
WORK = pathlib.Path("/kaggle/working")
CLEAN_DIR = WORK / "clean"                     # 24 kHz clips + metadata.csv
DS_DIR    = WORK / "f5data" / f"{DATASET_NAME}_custom"   # raw.arrow + duration.json + vocab.txt
CKPT_DIR  = WORK / "ckpts" / DATASET_NAME
for d in (CLEAN_DIR / "wavs", DS_DIR, CKPT_DIR): d.mkdir(parents=True, exist_ok=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
""")

md("## 1. Install IndicF5 (it carries its own F5-TTS training code) and patch two known issues")
code(r"""
%%bash
set -e
cd /kaggle/working
[ -d IndicF5 ] || git clone -q https://github.com/AI4Bharat/IndicF5.git
cd IndicF5 && pip install -q -e . 2>&1 | tail -2
pip install -q "huggingface_hub>=0.24" soundfile librosa 2>&1 | tail -1
""")

code(r"""
REPO = WORK / "IndicF5"
def one(pattern):
    hits = sorted(REPO.glob(pattern)); assert hits, pattern; return hits[0]
FINETUNE = one("**/train/finetune_cli.py")
PREPARE  = one("**/train/datasets/prepare_csv_wavs.py")
TRAINER  = one("**/model/trainer.py")

# (a) resume bug: the fork commented out `step = checkpoint["step"]`, so a resumed run crashes
t = TRAINER.read_text()
if '            # step = checkpoint["step"]' in t:
    t = t.replace('            # step = checkpoint["step"]', '            step = checkpoint["step"]')
    TRAINER.write_text(t); print("patched trainer resume step")
else:
    print("trainer resume line not found (already patched or code changed): check a resumed run")
# (b) 16 data-loader workers is too many for Kaggle's 4 CPUs
f = FINETUNE.read_text()
if "num_workers=16" in f:
    FINETUNE.write_text(f.replace("num_workers=16", "num_workers=4")); print("patched num_workers=4")
print(FINETUNE, PREPARE, TRAINER, sep="\n")
""")

md("## 2. Base model → F5-TTS starting checkpoint")
code(r"""
import torch
from huggingface_hub import snapshot_download, HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
base = snapshot_download("ai4bharat/IndicF5", allow_patterns=["model.safetensors", "checkpoints/vocab.txt", "config.json"],
                         token=os.environ["HF_TOKEN"])
VOCAB = os.path.join(base, "checkpoints", "vocab.txt")
vocab_chars = [l.rstrip("\n") for l in open(VOCAB, encoding="utf-8")]
print("vocab size:", len(vocab_chars))
print(open(os.path.join(base, "config.json")).read()[:600])

sd = load_file(os.path.join(base, "model.safetensors"))
print(len(sd), "tensors; first keys:", list(sd)[:3])
ema, skipped = {}, []
for k, v in sd.items():
    i = k.find("transformer.")
    if i >= 0:
        ema["ema_model." + k[i:]] = v.float()
    else:
        skipped.append(k)
print("kept", len(ema), "transformer tensors; skipped", len(skipped), skipped[:6])
ema["initted"] = torch.tensor(True)
ema["step"] = torch.tensor(0)
PRETRAIN_PT = WORK / "pretrained_indicf5.pt"
torch.save({"ema_model_state_dict": ema}, PRETRAIN_PT)   # no "step" key → trainer starts at 0 from these weights
del sd, ema
""")

md("## 3. Nushan's recordings (private) → clean 24 kHz clips → F5 dataset")
code(r"""
import csv, random, numpy as np, soundfile as sf, librosa
raw = snapshot_download(DATASET_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"])
vocab_set = set(vocab_chars)
rows, dropped, unknown = [], {"short/long": 0, "unknown chars": 0, "silent": 0}, set()
for meta in sorted(glob.glob(f"{raw}/session_*/metadata.csv")):
    sess = pathlib.Path(meta).parent
    for it in csv.DictReader(open(meta, encoding="utf-8"), delimiter="|"):
        text = it["text"].strip()
        bad = {c for c in text if c not in vocab_set and c != " "}
        if bad:
            unknown |= bad; dropped["unknown chars"] += 1; continue
        y, _ = librosa.load(str(sess / it["audio_file"]), sr=24000, mono=True)
        y, _ = librosa.effects.trim(y, top_db=35)
        if y.size == 0 or np.abs(y).max() < 0.02:
            dropped["silent"] += 1; continue
        d = len(y) / 24000
        if d < 1.0 or d > 25:
            dropped["short/long"] += 1; continue
        y = np.concatenate([np.zeros(int(0.12 * 24000)), y / np.abs(y).max() * 0.89, np.zeros(int(0.15 * 24000))])
        out = CLEAN_DIR / "wavs" / f"{sess.name}_{it['audio_file']}"
        sf.write(out, y.astype(np.float32), 24000, subtype="PCM_16")
        rows.append((str(out), text, d))
print(f"{len(rows)} clips, {sum(r[2] for r in rows)/3600:.2f} h kept; dropped {dropped}")
if unknown: print("characters missing from the IndicF5 vocab (their clips were dropped):", sorted(unknown))

random.seed(0); random.shuffle(rows)
HOLDOUT, TRAIN = rows[:10], rows[10:]      # holdout: voice reference + listening test, never trained on
with open(CLEAN_DIR / "metadata.csv", "w", encoding="utf-8") as fh:
    fh.write("audio_file|text\n")
    for path, text, _ in TRAIN:
        fh.write(f"{path}|{text}\n")         # this fork reads paths as written: keep them absolute
print("train", len(TRAIN), "holdout", len(HOLDOUT))
""")

code(r"""
import importlib.util, shutil
spec = importlib.util.spec_from_file_location("prep", PREPARE)
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
prep.PRETRAINED_VOCAB_PATH = pathlib.Path(VOCAB)    # the fork hard-codes a path from its authors' machine
shutil.rmtree(DS_DIR, ignore_errors=True)
prep.prepare_and_save_set(str(CLEAN_DIR), str(DS_DIR), is_finetune=True)
shutil.copy(VOCAB, DS_DIR / "vocab.txt")           # same vocab as the base model → same text embedding
print(sorted(p.name for p in DS_DIR.iterdir()))
""")

md("## 4. Resume from the private model repo, or start from IndicF5")
code(r"""
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(MODEL_REPO, private=True, exist_ok=True)
assert api.repo_info(MODEL_REPO).private, "the model repo must be private"
for old in CKPT_DIR.glob("*.pt"): old.unlink()
if "model_last.pt" in api.list_repo_files(MODEL_REPO):
    hf_hub_download(MODEL_REPO, "model_last.pt", token=os.environ["HF_TOKEN"], local_dir=str(CKPT_DIR))
    print("resuming from the last uploaded checkpoint")
else:
    shutil.copy(PRETRAIN_PT, CKPT_DIR / "model_last.pt")
    print("first run: starting from IndicF5")
""")

md("## 5. Train (stops itself at MAX_HOURS, then uploads)")
code(r"""
import threading
args = [str(FINETUNE), "--exp_name", "F5TTS_Base", "--dataset_name", DATASET_NAME,
        "--ckpt_dir", str(CKPT_DIR), "--data_dir", str(DS_DIR),
        "--tokenizer", "custom", "--tokenizer_path", VOCAB,
        "--learning_rate", str(LEARNING_RATE), "--batch_size_type", "frame",
        "--batch_size_per_gpu", str(BATCH_FRAMES), "--max_samples", "64",
        "--grad_accumulation_steps", str(GRAD_ACCUM), "--epochs", str(EPOCHS),
        "--num_warmup_updates", str(WARMUP),
        "--save_per_updates", str(SAVE_EVERY), "--last_per_steps", str(LAST_EVERY)]
cmd = ["accelerate", "launch", "--num_processes", "1", "--mixed_precision", MIXED_PRECISION] + args
print(" ".join(cmd))

upload_lock = threading.Lock()
def upload_last(tag):
    p = CKPT_DIR / "model_last.pt"
    if not p.exists(): return
    with upload_lock:
        tmp = WORK / "upload_model_last.pt"
        shutil.copy(p, tmp)              # copy first: training may rewrite the file mid-upload
        api.upload_file(path_or_fileobj=str(tmp), path_in_repo="model_last.pt", repo_id=MODEL_REPO,
                        commit_message=f"checkpoint ({tag})")
        tmp.unlink()
    print(f"[upload] model_last.pt pushed ({tag})", flush=True)

stop = threading.Event()
def uploader():
    while not stop.wait(UPLOAD_EVERY_MIN * 60):
        try: upload_last("periodic")
        except Exception as e: print("[upload] failed:", e, flush=True)
threading.Thread(target=uploader, daemon=True).start()

deadline = T0 + MAX_HOURS * 3600
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(REPO))
last = 0
for line in proc.stdout:
    s = line.rstrip()
    if any(w in s for w in ("Error", "error", "Traceback", "Loading checkpoint", "vocab", "nan")):
        print(s[-300:], flush=True)
    elif time.time() - last > 120 and ("loss" in s or "Epoch" in s):
        print(s[-200:], flush=True); last = time.time()
    if time.time() > deadline:
        print("time limit reached: stopping training", flush=True)
        proc.terminate(); break
proc.wait()
stop.set()
upload_last("end of session")
print("exit code", proc.returncode, "| session hours:", round((time.time() - T0) / 3600, 2))
""")

md("## 6. Export the voice (small file) and listen to a page of ঝড়ের রাত")
code(r"""
ck = torch.load(CKPT_DIR / "model_last.pt", map_location="cpu", weights_only=True)
print("trained updates so far:", ck.get("step"))
small = {k: v.half() for k, v in ck["ema_model_state_dict"].items() if k.startswith("ema_model.transformer.")}
VOICE = WORK / "scd_voice_ema_fp16.safetensors"
save_file(small, str(VOICE)); del ck
api.upload_file(path_or_fileobj=str(VOICE), path_in_repo=VOICE.name, repo_id=MODEL_REPO, commit_message="voice export")
api.upload_file(path_or_fileobj=VOCAB, path_in_repo="vocab.txt", repo_id=MODEL_REPO, commit_message="vocab")
print("uploaded", VOICE.name, round(VOICE.stat().st_size / 1e6), "MB")
""")

code(r"""
from f5_tts.infer.utils_infer import load_model, load_checkpoint, load_vocoder, infer_process
from f5_tts.model import DiT
from IPython.display import Audio, display
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4), vocab_file=VOCAB)
model = load_checkpoint(model, str(VOICE), dev, use_ema=True)
vocoder = load_vocoder()
ref_path, ref_text, _ = HOLDOUT[0]          # one of Nushan's clips that training never saw
wav, sr, _ = infer_process(ref_path, ref_text, TEST_TEXT, model, vocoder)
out = WORK / f"test_{time.strftime('%Y%m%d_%H%M')}.wav"
sf.write(out, wav, sr)
display(Audio(str(out)))
api.upload_file(path_or_fileobj=str(out), path_in_repo=f"samples/{out.name}", repo_id=MODEL_REPO,
                commit_message="listening test")
print("saved to the model repo: samples/" + out.name)
""")

nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("finetune_indicf5_kaggle.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
