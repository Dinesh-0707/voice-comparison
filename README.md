# Voice Comparison & Speaker Verification

A rebuilt, working version of an MSc dissertation project — the original
[forensic-voice-comparison-system](https://github.com/Dinesh-0707/forensic-voice-comparison-system)
scraped longitudinal audio of the same speakers over time from YouTube,
PBS, and C-SPAN to study long-term voice change for forensic use, with a
Flask backend and a planned React frontend. The scraped data, trained
embeddings, and frontend were never finished or committed in usable form
(the repo has Git LFS pointer files with no LFS content behind them, and
an empty frontend folder).

This version keeps the real technique — SpeechBrain's ECAPA-TDNN speaker
embedding model, compared with cosine similarity — working end-to-end on
[LibriSpeech](https://www.openslr.org/12/) (public domain, built
specifically for speaker verification research), with a lightweight
Streamlit UI in place of the unfinished React frontend, so it's something
you can actually run and try.

**Result on this run**: 98.2% pairwise verification accuracy across 276
comparisons (36 same-speaker, 240 different-speaker), with a clear
separation between distributions — mean cosine similarity 0.70 for
same-speaker pairs vs. 0.10 for different-speaker pairs.

## Pipeline
1. `src/select_clips.py` — picks 6 speakers × 4 clips each from LibriSpeech
   dev-clean, spread across different chapters (LibriSpeech's closest
   analogue to different recording sessions).
2. `src/extract_embeddings.py` — runs each clip through
   `speechbrain/spkrec-ecapa-voxceleb` to get a 192-dim speaker embedding.
   **Offline step only** — needs `requirements-extract.txt` (torch,
   torchaudio, speechbrain).
3. `src/compute_similarity.py` — pairwise cosine similarity across all
   clips, labels same/different speaker, sweeps for the accuracy-maximizing
   verification threshold.
4. `src/app.py` — the Streamlit app. Reads the precomputed CSVs only —
   **no torch/speechbrain needed at runtime**, which is what keeps this
   deployable for free (the original project's dependency on GPU-friendly
   ML libraries is exactly why a naive redeploy wouldn't fit a free host).

## Run it locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

## Reproduce the embeddings from scratch
```bash
pip install -r requirements-extract.txt
# Download & extract LibriSpeech dev-clean (~337MB) into data/LibriSpeech/
curl -o data/dev-clean.tar.gz https://www.openslr.org/resources/12/dev-clean.tar.gz
tar -xzf data/dev-clean.tar.gz -C data/
python src/select_clips.py
python src/extract_embeddings.py
python src/compute_similarity.py
```

## Why this exists (for recruiters reading this)
- Shows the ability to look at an unfinished, real research project, spot
  exactly what's actually missing (data, models, frontend — not just "needs
  polish"), and make a defensible engineering call about what's worth
  rebuilding versus what to scope out.
- A genuine ML pipeline (pretrained embedding model, similarity search,
  threshold selection) rather than a pandas-and-a-chart project.
- Deliberately split into an offline heavy-compute step and a lightweight
  runtime app — the same pattern that makes it possible to host for free.
