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

## Expanding the curated collection

Run these commands from the TilQory root on macOS with the original seven-shard train.jsonl and curated manifest in place. Use one writer at a time. The first command prepares separate evaluation and review data, and the second adds KSC training shards 7–13 inclusive. Increase --through for later batches. The downloader reuses verified files under work/asr/expansion. Rebuilding with a smaller range replaces the expanded snapshot.

```sh
export PYTHONPATH="$PWD/work/venv/lib/python3.9/site-packages"
speech/.venv/bin/python speech/dataset/supplement.py
speech/.venv/bin/python speech/dataset/expand.py --through 13
open work/asr/expanded.html
```

The new training records pass the existing audio filters and a Cyrillic text check. Existing IDs, exact decoded PCM duplicates, previously held clips and exact normalized prompts from available FLEURS splits and the local code-switch evaluation are screened when adding clips. Distinct readings of the same sentence can remain. No speaker-disjoint or human alignment guarantee is made. Before publishing, expand.py reads all training clips back and checks hashes, sample counts, rates, channels and unique IDs.

- work/asr/train_expanded.jsonl combines the original curated set with verified additions. train_added.jsonl contains the additions only. Resolve audio paths relative to work/asr.
- expanded.json and expanded.html cover this snapshot. The original dashboard describes the original run.
- [Tim2190 Kazakh Code-Switching ASR Benchmark](https://huggingface.co/datasets/Tim2190/kazakh-codeswitch-asr) is kept for evaluation only in codeswitch_eval.jsonl. It is labeled CC BY 4.0. Converted to mono 16 kHz with afconvert. Both references and per-clip source links are preserved.
- [diaslmb/KSC2](https://huggingface.co/datasets/diaslmb/KSC2) shard 0 is kept separately in ksc2_review.jsonl. Original [ISSAI KSC2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) includes earlier corpora. Original split membership and mirror licensing need confirmation before use. Review records may overlap training. Do not use these as an independent test.
- From speech/, `.venv/bin/python train_small.py --expanded` uses a separate data/expanded checkpoint. Without that option the trainer still uses train_curated.jsonl and data/v02. Keep the chosen manifest unchanged for a resume.

## Conversational Kazakh review

From the repo root with the existing local manifests, FastConformer checkpoint
in work/nemo/kkr.nemo and sibling BUZZplugin_for_nemo checkout, run:

```sh
export PYTHONPATH=work/venv/lib/python3.9/site-packages:../BUZZplugin_for_nemo:speech/dataset
speech/.venv/bin/python speech/dataset/conversation.py
speech/.venv/bin/python speech/dataset/interview.py
speech/.venv/bin/python speech/dataset/review_speech.py
```

The first two commands fetch checksum-pinned kk000 data from
[ESPnet YODAS](https://huggingface.co/datasets/espnet/yodas) and run local ASR.
Retain the dataset attribution and original video IDs (https://youtu.be/VIDEO_ID)
with clips. Check source credits and license terms before redistribution.
The interview is [ygFnZxQRIj4](https://youtu.be/ygFnZxQRIj4).
Open work/asr/conversation.html in place so the relative FLAC links work.

The initial run yielded 455 interview drafts and 1,341 caption candidates.
Three duplicate recordings were collapsed, preferring interview drafts.
Of 1,793 clips (181.23 minutes), 73 contained whole-word or phrase matches
in the draft text. See work/asr/phrase_candidates.jsonl. Captions include
translations and music. Listen for language, speaker overlap, clipped words,
and exact wording. Keep all review files out of training and evaluation.
The local conversation_seed.jsonl is a separate listening pass on seven clips,
pending human review. It is not regenerated by these scripts.

slang.tsv separates slang from particles, fillers, reductions and Russian
code-switching. Sources include [Tengri](https://tengrinews.kz/curious/zumeryi-pridumali-novyiy-kazahskiy-yazyik-razbiraemsya-563547/)
and [Informburo](https://informburo.kz/kaz/masele/trendke-ainalgan-sleng-zastar-tilinin-subarlanuynan-qazaq-tili-qagazu-korip-otyr-ma).
Editorial entries are suggestions. Interview numbers identify clip indices.
Glosses and example sentences are illustrative. Do not automatically replace
spoken forms with glosses or interpret a match as proof of slang usage.

### FastConformer pilot and listening priorities

Using the environment above, run these scripts from the project root.

```sh
speech/.venv/bin/python speech/dataset/benchmark.py
speech/.venv/bin/python speech/dataset/screen.py
speech/.venv/bin/python speech/dataset/review_speech.py
```

The benchmark uses the 12 held-out dev recordings in data/v02/baselines.json
and the same 31 mixed clips for both transcription conventions. Scores are
corpus edit rates after case folding and tokenizing alphanumeric runs.
CER includes the spaces between tokens. Decode times exclude loading and I/O.
This pilot compares decoders without a language model on four CPU threads.
See work/asr/fastconformer.json for counts and timings.

| Reference | Greedy WER / CER | Beam WER / CER |
| --- | --- | --- |
| Read | 13.38% / 7.46% | 12.74% / 7.37% |
| Mixed verbatim | 21.51% / 7.23% | 20.96% / 6.97% |
| Mixed written | 9.83% / 2.98% | 9.45% / 2.72% |

Screening prioritizes 98 unique caption matches (352 seconds) in the
Listen first dashboard filter. The other 1,695 clips are in hold.jsonl.
Source flags are precautionary. Agreement with the model favors easy clips
and cannot establish correctness. Keep both groups out of training until
reviewed, and never use this filtered queue to estimate general accuracy.

The listening dashboard defaults to an AI shortlist. An additional listening
pass flagged 14 clips, including three of the 98 caption matches with music.
The Listen first filter therefore shows 95. The AI shortlist contains 15
interview clips plus seven if the local seed is available. These are review
subsets and must not be counted as additional hours. Replay the audio, edit
the proposed wording, and select Accept or Reject. Editing after acceptance
resets the decision to Pending. Export decisions before closing or reloading.
The JSONL export includes pending edits and rejected clips, so it is not a
training manifest. No decisions are uploaded or applied automatically.

### Vocabulary expansion and KSC2 screening

Run speech/dataset/dialogue.py using the Python environment above, then
rerun review_speech.py and choose KSC2 vocabulary. The first run downloads
about 1.7 GB from [diaslmb/KSC2](https://huggingface.co/datasets/diaslmb/KSC2).
See [ISSAI's original corpus description](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2)
for the mix of speech sources. The mirror lacks program-level provenance.
Do not infer dialogue, speaker identity or license from the mirror's metadata.

The expanded TSV contains 300 search forms, including 67 labeled slang.
The 252 editorial additions have illustrative examples, not corpus quotations.
A string match does not establish meaning, register or pronunciation.
For example, топ may mean a group, and от may refer to fire.

Across shards 12, 65 and 95, 494 review clips (1.0899 hours) matched 67
distinct forms. The additional 361 clips matching only да remain in
ambiguous_da.jsonl outside the dashboard. 395 candidates failed the
16 kHz mono requirement. The retained batch includes read speech.
Exact audio and normalized transcript checks do not exclude near duplicates.
The source, speaker and usage need review before any training use.
No training manifest is modified. Review audio and reports stay local.
