# TilQory v0.1

From the repository root on macOS with Python 3.9 and curl

```sh
python3 -m venv work/venv
work/venv/bin/python -m pip install -r requirements.txt
work/venv/bin/python scripts/test_collect.py
work/venv/bin/python scripts/collect.py --target 100000000
```

The collector verifies SHA-256 for the [training split](https://huggingface.co/datasets/PiotrSty/kazakh-open-corpus) and [tokenizer](https://huggingface.co/PiotrSty/HIP-kazakh-64k). Downloads use about 794 MB. Run scripts/sample.py first if using the optional --sample mode.

Refresh work/corpus/index.html during collection. The train.parquet file is replaced only after a successful run. Sample mode writes to work/pilot instead. Each run starts at the first row and finishes at the end of a batch or at exhaustion. This can bias source proportions. Do not run two jobs against the same directory.

Counts exclude special tokens. The screen checks the first 1,200 characters for Cyrillic Kazakh letters and compares five languages with Lingua. It can miss other scripts and mixed text. Deduplication compares case-folded, whitespace-normalized documents and whole lines of 200+ characters within this run. It cannot catch all paraphrases or evaluation overlap. Inspect record licenses, attribution, personal data and quality before sharing. No publication is performed.

After collection finishes, check every normalized document hash and license label, verify uniqueness and totals, and re-tokenize the first document in each verification batch. Build the standalone report with

```sh
work/venv/bin/python scripts/verify.py > work/corpus/verified.json && work/venv/bin/python scripts/dashboard.py
```

Open work/corpus/report.html. This is a snapshot. Regenerate it after each collection.
