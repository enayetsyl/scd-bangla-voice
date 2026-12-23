# scd-bangla-voice

A Bangladeshi-accent Bangla text-to-speech voice for the school's books and app, made by
**fine-tuning [AI4Bharat IndicF5](https://huggingface.co/ai4bharat/IndicF5)** (MIT licence)
on about 2 hours of one speaker's recordings, using Kaggle's free GPU.

This repository holds **code only**. The speaker's recordings and the trained model are personal
data and live in **private** Hugging Face repos; `.gitignore` keeps audio, models and `.env` out of git.

## Pipeline

| Step | Where | What |
|---|---|---|
| 1. Script | laptop | `python scripts/build_script.py` picks ~2,000 clean Bangla sentences from the school's book texts and stories (covers every Bangla sound and letter cluster found in them), split into 20 sessions of 100 → `data/script/session_XX.json` |
| 2. Record | phone or PC browser | **https://enayetsyl.github.io/scd-bangla-voice/recorder/** (GitHub Pages; the page holds no data). Open a session file, record one sentence at a time as 16-bit WAV (no echo cancellation / noise suppression / auto gain). Clips are kept in the browser (IndexedDB) and survive reloads; **Download session (zip)** gives `session_XX.zip` = `sNNNN.wav` + `metadata.csv` + `skipped.json`, sent as a WhatsApp *document* (not re-encoded). On a laptop it can also write to a folder. Speaker guide: `docs/recording-guide-bn.md` |
| 3. Check | laptop | `python scripts/check_takes.py` flags clipped, quiet, rushed or paused takes → `data/reports/` |
| 4. Upload | laptop | `python scripts/upload_dataset.py` pushes the sessions to the **private** HF dataset `<HF_USER>/scd-bangla-voice-data` (refuses if the repo is public) |
| 5. Train | Kaggle | `notebooks/finetune_indicf5_kaggle.ipynb`: cleans the clips (24 kHz, trim, normalise), fine-tunes IndicF5, uploads `model_last.pt` to the **private** model repo every hour and at the end, resumes next session, exports `scd_voice_ema_fp16.safetensors`, and reads a test page |

## One-tap links

`recorder/?s=<name>` opens the recorder with `recorder/sessions/<name>.json` already loaded, so the speaker picks no file:
`jolly-g1` (6 chants, one clip each), `voice-en-1`, `voice-en-2`, `voice-en-3` (100 English lines, about 16 minutes of speech).
Session files hold text only. Recordings stay in the speaker's browser until they download the zip.

## Set-up

```bash
pip install -r requirements.txt
cp .env.example .env                                  # then add HF_TOKEN and HF_USER
cp config/sources.example.json config/sources.json    # then fix the paths for this machine
python scripts/build_script.py
```

Kaggle: upload the notebook (*File → Import notebook*), add the secret `HF_TOKEN`, turn on GPU + Internet,
check `HF_USER` in the first code cell, *Run All*. Accept the IndicF5 terms on Hugging Face once first.

## Notes

- `notebooks/make_notebook.py` generates the `.ipynb`; edit that file, not the notebook JSON.
- The notebook targets the **AI4Bharat/IndicF5 GitHub fork**, which differs from upstream F5-TTS
  (needs `--ckpt_dir/--data_dir`, ignores `--pretrain`, has a resume bug that the notebook patches).
  See the docstring at the top of `make_notebook.py`.
- F5-style models always take a short reference clip at inference time; after fine-tuning, use one of the
  speaker's own clips as that reference.
- Islam-book sentences are limited to exercise questions, so no Qur'an, hadith or du'a translation goes
  into the recording script. Sentences with digits are left out (numbers are read in words).
- Consent: the speaker has agreed to this use of his voice. IndicF5's terms allow cloning only voices you
  have permission for.
