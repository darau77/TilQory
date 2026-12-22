# TilQory ASR v0.2

From the speech folder, test the 256-clip pilot with

```sh
.venv/bin/python speech.py transcribe data/demo.wav --model data/v02/model-256
```

Check progress with `tail -5 small-full.log`. Each line counts clips, reports mean training loss over the latest eight batches and shows seconds since restart. One complete pass ends at 25,763 clips with the current manifest. The final model and benchmark are written to data/v02/model-25763 and data/v02/results-25763.json. The default speech.py model remains v0.1.

If interrupted, after confirming the previous process has stopped, run

```sh
.venv/bin/python -u train_small.py >> small-full.log 2>&1
```

Only run one trainer at a time. Every 256 clips, data/v02/resume.pt is replaced atomically with trainable weights, AdamW state, loss history, clip position and the manifest digest. Use only your own checkpoint. Keep the curated manifest and recordings unchanged while training. Model weights, data and logs are local and excluded from git.

## Experiment

[Multilingual Whisper Small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d) is installed in data/small. Training uses the curated KSC training split with seed 42, batches of eight and learning rate 0.00002. Only the final four decoder blocks' cross-attention and selected normalization layers update. The initial 256 clips used half precision in the frozen encoder. Subsequent updates use full precision after a numerical failure in the half-precision run. The full exported checkpoint retains original precision for frozen weights.

The benchmark uses the same 12 FLEURS development prompts as v0.1, with four-token repetition blocking, a 128-token generation cap and case-insensitive word scoring. The script checks prompt identity, reuses the saved v0.1 comparison and filters matching normalized prompts from KSC. The pilot scores are 90.45% WER for Tiny v0.1, 71.34% for unmodified Small and 68.79% for Small after 256 clips. This small, reused development set cannot establish accuracy on new speakers or conversational speech. Keep the official test set for a separate evaluation.
