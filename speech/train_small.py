"""One shuffled pass over curated KSC, with resumable decoder updates."""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers.modeling_outputs import BaseModelOutput
from speech import load, samples, encode, evaluate

root = Path('../work/asr')
base = 'data/small'


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(path)


def benchmark(directory, rows):
    p, m = load(directory)
    m.generation_config.no_repeat_ngram_size = 4
    states = torch.cat([encode(p, m, [r[2] for r in rows[i:i+4]]) for i in range(0,12,4)])
    return evaluate(p, m, states, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0, help='Stop after this many clips, 0 for all')
    parser.add_argument('--expanded', action='store_true',
                        help='Start or resume a separate run with the expanded KSC manifest')
    args = parser.parse_args()
    out = Path('data/expanded' if args.expanded else 'data/v02')
    out.mkdir(exist_ok=True)
    checkpoint = out/'resume.pt'
    test = samples()[:12]
    refs = [list(r[:2]) for r in test]
    assert refs == json.loads(Path('results.json').read_text())['held_out']
    def norm(t):
        return ' '.join(re.findall(r'\w+', t.casefold()))
    forbidden = {norm(t) for _, t in refs}
    manifest = 'train_expanded.jsonl' if args.expanded else 'train_curated.jsonl'
    data = (root/manifest).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rows = [r for r in map(json.loads, data.splitlines()) if norm(r['text']) not in forbidden]
    random.Random(42).shuffle(rows)
    end = args.limit or len(rows)
    assert 0 < end <= len(rows)
    ref_path = out/'baselines.json'
    if not ref_path.exists():
        write(ref_path, dict(refs=refs, tiny=json.loads(Path('comparison.json').read_text())['model'],
                             small=benchmark(base, test)))
    report = json.loads(ref_path.read_text())
    assert report['refs'] == refs
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    p, m = load(base)
    m.requires_grad_(False)
    for layer in m.model.decoder.layers[-4:]:
        layer.encoder_attn.requires_grad_(True)
        layer.encoder_attn_layer_norm.requires_grad_(True)
        layer.final_layer_norm.requires_grad_(True)
    params = {n:v for n,v in m.named_parameters() if v.requires_grad}
    m.to(device)
    opt = torch.optim.AdamW(params.values(), lr=2e-5)
    start, losses = 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert digest == state['digest'] and params.keys() == state['weights'].keys()
        m.load_state_dict(state['weights'], strict=False)
        opt.load_state_dict(state['optimizer'])
        start, losses = state['clips'], state['losses']
        del state
    assert end >= start
    print(device, 'trainable', sum(v.numel() for v in params.values()), 'range', start, end)
    fallback = None
    now = time.monotonic()
    m.model.decoder.train()
    for i in range(start, end, 8):
        batch = rows[i:min(i+8,end)]
        waves = []
        for r in batch:
            w, rate = sf.read(root/r['audio'], dtype='float32')
            assert rate == 16000 and w.ndim == 1
            waves.append(w)
        features = p.feature_extractor(waves, sampling_rate=16000, return_tensors='pt').input_features
        with torch.no_grad():
            states = m.model.encoder(features.to(device, dtype=m.model.encoder.dtype)).last_hidden_state.float()
        labels = p.tokenizer([' '+r['text'] for r in batch], padding=True, return_tensors='pt')
        y = labels.input_ids.masked_fill(labels.attention_mask==0, -100)[:,1:]
        opt.zero_grad(set_to_none=True)
        loss = m(encoder_outputs=BaseModelOutput(last_hidden_state=states),
                 labels=y.to(device), output_attentions=True, use_cache=False).loss
        loss.backward()
        norm_value = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
        if not torch.isfinite(norm_value).item() or not torch.isfinite(loss).item():
            print('Retrying batch on CPU at', i, 'loss', loss.item())
            opt.zero_grad(set_to_none=True)
            if fallback is None:
                _, fallback = load(base)
                fallback.requires_grad_(False)
            fallback.zero_grad(set_to_none=True)
            cpu_params = dict(fallback.named_parameters())
            with torch.no_grad():
                for name, param in params.items():
                    cpu_params[name].copy_(param.detach().cpu())
                    cpu_params[name].requires_grad_(True)
            loss = fallback(input_features=features, labels=y, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([cpu_params[n] for n in params], 1., error_if_nonfinite=True)
            for name, param in params.items():
                param.grad = cpu_params[name].grad.to(device)
        opt.step()
        losses.append(loss.item())
        done = i+len(batch)
        if i == start or done%64 == 0 or done == end:
            print(done, 'loss', round(sum(losses[-8:])/len(losses[-8:]),4),
                  'elapsed', round(time.monotonic()-now,1))
        if done%256 == 0 or done == end:
            tmp = checkpoint.with_suffix('.tmp')
            torch.save(dict(digest=digest, clips=done, losses=losses, optimizer=opt.state_dict(),
                            weights={n:v.detach().cpu() for n,v in params.items()}), tmp)
            tmp.replace(checkpoint)
    del m, opt, params, layer
    # Start from original full-precision weights for the frozen layers.
    p, model = load(base)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state['weights'], strict=False)
    directory = out/f'model-{end}'
    model.save_pretrained(directory)
    p.save_pretrained(directory)
    del model, state
    report.update(clips=end, available=len(rows), seconds=sum(r['seconds'] for r in rows[:end]),
                  digest=digest, losses=losses, trained=benchmark(directory, test))
    write(out/f'results-{end}.json', report)
    print('Saved', directory, 'WER', {k:report[k]['wer'] for k in ('tiny','small','trained')})


if __name__ == '__main__':
    main()
