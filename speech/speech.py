"""Small Kazakh ASR experiment. Run from the experiment directory."""
import argparse
import io
import os
import json
import random
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/hf").resolve()))

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

torch.set_num_threads(4)
torch.manual_seed(42)


def load(directory):
    processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language="kk", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(directory, local_files_only=True)
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    return processor, model.eval()


def samples():
    # Use one recording per prompt. Reserve unseen sentences before training.
    unique = {}
    for line in Path("data/dev.tsv").read_text().splitlines():
        key, name, raw, normalized, _, frames, gender = line.split("\t")
        if int(frames) <= 16000 * 15:
            unique.setdefault(normalized, (name, raw))
    rows = list(unique.values())
    random.Random(42).shuffle(rows)
    selected = dict(rows[:76])
    waves = {}
    with tarfile.open("data/dev.tar.gz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name in selected and member.isfile():
                wave, rate = sf.read(io.BytesIO(archive.extractfile(member).read()), dtype="float32")
                assert rate == 16000 and wave.ndim == 1
                waves[name] = wave
    assert len(waves) == 76
    sf.write("data/demo.wav", waves[rows[0][0]], 16000, subtype="FLOAT")
    return [(name, label, waves[name]) for name, label in selected.items()]


@torch.no_grad()
def encode(p, m, waves):
    features = p.feature_extractor(waves, sampling_rate=16000, return_tensors="pt").input_features
    return m.model.encoder(features).last_hidden_state


@torch.no_grad()
def decode(p, m, states, limit=128):
    ids = m.generate(encoder_outputs=BaseModelOutput(last_hidden_state=states),
                     language="kk", task="transcribe", max_new_tokens=limit)
    return p.batch_decode(ids, skip_special_tokens=True)


def distance(a, b):
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(costs[j + 1] + 1, row[-1] + 1, costs[j] + (x != y)))
        costs = row
    return costs[-1]


def evaluate(p, m, states, rows):
    predictions = []
    for i in range(0, len(rows), 4):
        predictions.extend(decode(p, m, states[i:i+4]))
    def words(s):
        return re.findall(r"\w+", s.casefold())
    pairs = [(words(r[1]), words(h)) for r,h in zip(rows, predictions)]
    assert len(pairs) == len(rows)
    wer = sum(distance(a,b) for a,b in pairs) / sum(len(a) for a,b in pairs)
    print("WER", wer, predictions[0])
    return {"wer": wer, "predictions": predictions}


def train():
    p, m = load("base")
    rows = samples()
    print("Encoding", len(rows))
    states = torch.cat([encode(p, m, [r[2] for r in rows[i:i+4]]) for i in range(0,len(rows),4)])
    report = {"train_files": [r[0] for r in rows[12:]],
              "train_seconds": sum(len(r[2]) for r in rows[12:])/16000,
              "held_out": [r[:2] for r in rows[:12]]}
    report["base"] = evaluate(p, m, states[:12], rows[:12])
    for name, param in m.named_parameters():
        param.requires_grad_("decoder.layers" in name and ("encoder_attn" in name or "layer_norm" in name))
    params = [v for v in m.parameters() if v.requires_grad]
    print("Trainable parameters", sum(v.numel() for v in params))
    opt = torch.optim.AdamW(params, lr=0.0001)
    labels = p.tokenizer([" " + r[1] for r in rows], padding=True, return_tensors="pt")
    targets = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)[:,1:]
    m.train()
    for epoch in range(3):
        losses = []
        for idx in (torch.randperm(64)+12).split(4):
            opt.zero_grad()
            y = targets[idx]
            y = y[:, (y != -100).any(dim=0)]
            loss = m(encoder_outputs=BaseModelOutput(last_hidden_state=states[idx]),
                     labels=y, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            losses.append(loss.item())
        print("Epoch", epoch+1, sum(losses)/len(losses))
        report.setdefault("loss", []).append(sum(losses)/len(losses))
    m.eval()
    m.save_pretrained("model")
    p.save_pretrained("model")
    p, m = load("model")
    report["trained"] = evaluate(p, m, states[:12], rows[:12])
    Path("results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def transcribe(path, directory):
    p, m = load(directory)
    m.generation_config.no_repeat_ngram_size = 4
    with tempfile.TemporaryDirectory() as folder:
        wav = str(Path(folder)/"audio.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                        str(Path(path).resolve()), wav], check=True)
        for chunk in sf.blocks(wav, blocksize=16000*25, dtype="float32"):
            print(decode(p, m, encode(p,m,[chunk]), 400)[0].strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train","transcribe"])
    parser.add_argument("audio", nargs="?")
    parser.add_argument("--model", default="model")
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.audio:
        transcribe(args.audio, args.model)
    else:
        parser.error("Supply an audio file")
