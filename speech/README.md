# TilQory Kazakh speech experiment

Run from this folder on macOS. The trained checkpoint is in model/.
Audio stays local. For best results use a short clip with one speaker.

```sh
.venv/bin/python speech.py transcribe data/demo.wav
.venv/bin/python speech.py transcribe "/path/to/recording.m4a"
```

macOS afconvert handles input formats. Longer files are split every 25 seconds and words at boundaries may be lost. Silence can produce invented words.

## Reproduce from scratch

Tested with Python 3.9 on Apple Silicon. Training replaces model/ and results.json.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
bash download.sh
.venv/bin/python -u speech.py train
```

The experiment adapts [Whisper Tiny](https://huggingface.co/openai/whisper-tiny) on [Google FLEURS](https://huggingface.co/datasets/google/fleurs) Kazakh read speech. It repurposes part of the development split for this pilot, so scores are internal only. The official test split is untouched. The script selects one recording per normalized sentence up to 15 seconds, shuffles with seed 42, holds out 12 and trains on 64. Speakers may overlap. Training updates decoder cross-attention and normalization for three epochs. The frozen encoder runs once.

results.json lists training filenames, held-out references, predictions and word error rates. The score sums word insertions, deletions and substitutions and divides by the total reference words after case folding and punctuation removal. Lower is better. Insertions can push the score above 100%.

Run `.venv/bin/python compare.py` after training to reproduce comparison.json. With ordinary greedy decoding the baseline and trained WER were 164.3% and 91.7%. Blocking repeated four-token sequences reduced them to 139.5% and 90.4%. The CLI uses this setting. We selected it on these same 12 clips, so the result is exploratory. Transcripts still need extensive correction.
