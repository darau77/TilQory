"""Prepare KSC training clips without loading a shard into memory."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'work/asr'
URL = ('https://huggingface.co/datasets/Shirali/ISSAI_KSC_335RS_v_1_1/'
       'resolve/51cd488df39a5d8db011301580446195331bb773/data/')
SHARDS = json.loads((HERE / 'ksc.json').read_text())


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(name):
    path = OUT / name
    if not path.exists():
        partial = OUT / (name + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '4', '-C', '-', '-o',
                        str(partial), URL + name], check=True)
        if checksum(partial) != SHARDS[name]:
            raise ValueError(f'Bad checksum, move {partial} aside and retry')
        partial.replace(path)
    elif checksum(path) != SHARDS[name]:
        raise ValueError(f'Bad checksum on {path}')
    return path


def clean(row, seen):
    text = ' '.join(unicodedata.normalize('NFC', row['text'] or '').split())
    if not re.search('[а-яёәғқңөұүһі]', text.lower()):
        return 'no Cyrillic transcript'
    try:
        raw = row['audio']['bytes']
        wave, rate = sf.read(io.BytesIO(raw), dtype='int16')
    except (sf.LibsndfileError, TypeError, ValueError):
        return 'decode error'
    if rate != 16000 or wave.ndim != 1:
        return 'wrong audio format'
    if not 16000 <= len(wave) <= 480000:
        return 'outside 1–30 seconds'
    rms = np.sqrt(np.mean(np.square(wave.astype(np.float32))))
    if rms < 33:
        return 'very quiet'
    if np.mean((wave >= 32760) | (wave <= -32760)) > .01:
        return 'clipping'
    key = hashlib.sha256(wave.tobytes()).hexdigest()
    if key in seen:
        return 'duplicate audio'
    seen.add(key)
    rel = Path('clips') / key[:2] / (key + '.flac')
    path = OUT / rel
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        temp = path.with_suffix('.tmp')
        if raw.startswith(b'fLaC'):
            temp.write_bytes(raw)
        else:
            sf.write(temp, wave, rate, format='FLAC', subtype='PCM_16')
        temp.replace(path)
    return dict(audio=str(rel), text=text, seconds=len(wave)/rate,
                id=row['uttID'], source='ISSAI KSC v1.1', split='train')


def publish(rows, rejects, target, counts):
    seconds = sum(r['seconds'] for r in rows)
    hours = seconds / 3600
    stats = dict(hours=hours, clips=len(rows), rejected=dict(rejects),
                 goal=target, by_shard=counts)
    for name, content in [('train.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)),
                          ('stats.json', json.dumps(stats, indent=2))]:
        tmp = OUT / (name+'.tmp')
        tmp.write_text(content)
        tmp.replace(OUT / name)
    with (OUT / 'index.tmp').open('w') as f:
        f.write((HERE/'template.html').read_text().replace('STATS_JSON',json.dumps(stats))
                .replace('SAMPLES_JSON',json.dumps(rows[::max(1,len(rows)//20)][:20],
                                                   ensure_ascii=False).replace('<','\\u003c')))
    (OUT/'index.tmp').replace(OUT/'index.html')
    print(f'{hours:.2f} hours | {len(rows)} clips | {rejects}', flush=True)
    return hours


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=50)
    parser.add_argument('--cached', action='store_true', help='Process complete local shards only')
    args = parser.parse_args()
    if not 0 < args.hours <= 350:
        parser.error('Choose a positive target up to 350 hours')
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen, rejects, counts = [], set(), Counter(), {}
    for name in SHARDS:
        if args.cached and not (OUT/name).exists():
            continue
        path = fetch(name)
        start = len(rows)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                result = clean(row, seen)
                if isinstance(result, str):
                    rejects[result] += 1
                else:
                    rows.append(result)
        counts[name] = len(rows)-start
        if publish(rows, rejects, args.hours, counts) >= args.hours:
            return
    if not args.cached:
        raise SystemExit('Training split exhausted below target')


if __name__ == '__main__':
    main()
