"""Verify every exported file against the manifest and check dashboard totals."""
import hashlib
import json
from pathlib import Path
import soundfile as sf

root = Path(__file__).resolve().parents[2] / 'work/asr'
stats = json.loads((root/'stats.json').read_text())
seen = set()
frames = 0
for line in (root/'train.jsonl').open():
    r = json.loads(line)
    path = root/r['audio']
    samples, rate = sf.read(path, dtype='int16')
    assert rate == 16000 and samples.ndim == 1 and len(samples) == round(rate*r['seconds'])
    assert path.stem == hashlib.sha256(samples.tobytes()).hexdigest()
    assert path.stem not in seen and r['text'].strip() and r['split']=='train'
    seen.add(path.stem)
    frames += len(samples)
assert len(seen) == stats['clips'] == sum(stats['by_shard'].values())
assert abs(frames/57600000 - stats['hours']) < 1e-6
assert json.dumps(stats) in (root/'index.html').read_text()
print(f'Verified {len(seen)} unique files, {frames/57600000:.3f} hours')
