# TilQory · Kazakh speech collection

From the TilQory root, use the existing speech environment and corpus PyArrow installation. On a fresh checkout create speech/.venv and install speech/requirements-lock.txt and pyarrow==17.0.0 into it.

```sh
bash speech/dataset/run.sh --hours 50
speech/.venv/bin/python speech/dataset/verify.py
open work/asr/index.html
```

Use `--cached` to rebuild from complete local files only. One writer at a time. Each run starts from the first file, reuses cached files, and replaces the manifest and report after each shard. Refresh the local dashboard to see progress. Each download resumes from its .part file and is checked against the pinned SHA-256 in ksc.json. Budget about 7 GB for 50 hours including the source files. Collection stops at a shard boundary. The first shards may have skewed speaker or topic distributions.

## Outputs

- work/asr/train.jsonl contains one record per clip. Resolve audio paths relative to the manifest. Text is NFC normalized with whitespace collapsed. The id is the source utterance ID.
- work/asr/clips contains 16 kHz mono FLAC files addressed by SHA-256 of decoded signed 16-bit PCM. Use the manifest to select clips, since previous runs may have left other files.
- work/asr/stats.json and index.html give hours, acceptance counts and rejection reasons. The dashboard samples up to 20 recordings.
- verify.py decodes the entire manifest, checks uniqueness and durations, and reconciles totals. These checks cannot verify the language or alignment of each transcript. Review samples before training.

The filter requires a Cyrillic letter, 1–30 seconds of mono 16 kHz audio, RMS of at least 33 on a 16-bit scale and at most 1% near-full-scale samples. Identical audio is counted once. Different speakers reading the same sentence are allowed.

## Source and split

[Khassanov et al., 2021, ISSAI Kazakh Speech Corpus](https://aclanthology.org/2021.eacl-main.58/), [KSC 335RS v1.1 mirror](https://huggingface.co/datasets/Shirali/ISSAI_KSC_335RS_v_1_1/tree/51cd488df39a5d8db011301580446195331bb773), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include filtering, deduplication, text normalization and local file organization. Only training shards are listed. Reserve the official dev split for tuning and test for final evaluation. Avoid double-counting KSC within KSC2. Common Voice and FLEURS are excluded from this collection. The earlier speech.py pilot still uses FLEURS and does not consume this manifest.
