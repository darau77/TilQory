"""Append verified KSC shards without changing the v0.2 training manifest."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import subprocess

import soundfile as sf
from collect import HERE, OUT, SHARDS, URL, checksum, clean, pq

CACHE = OUT/'expansion'
BASE = OUT/'train_curated.jsonl'
FIRST = 7


def get_file(name, url, expected):
    path = CACHE/name
    if not path.exists():
        tmp = CACHE/(name+'.part')
        subprocess.run(['curl', '--retry', '4', '-fsSL', '-C', '-', url+name,
                        '-o', str(tmp)], check=True)
        if checksum(tmp) != expected:
            raise ValueError(f'Bad checksum on {tmp}')
        tmp.replace(path)
    elif checksum(path) != expected:
        raise ValueError(f'Bad checksum on {path}')
    return path


def verify(rows):
    seen, ids = set(), set()
    for r in rows:
        file = OUT/r['audio']
        if r['id'] in ids or file.stem in seen or not r['text'].strip():
            raise ValueError(f'Duplicate or missing label {file}')
        ids.add(r['id'])
        seen.add(file.stem)
        wave, rate = sf.read(file, dtype='int16')
        if (rate != 16000 or wave.ndim != 1 or len(wave) != round(rate*r['seconds'])
                or hashlib.sha256(wave.tobytes()).hexdigest() != file.stem):
            raise ValueError(f'Invalid audio {file}')


def write(name, content):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def encode(rows):
    return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)


def held_texts():
    blocked = set()
    for name in ('dev','test'):
        path = HERE.parent/f'data/{name}.tsv'
        if path.exists():
            blocked.update(line.split('\t')[3] for line in path.read_text().splitlines())
    mixed = OUT/'codeswitch_eval.jsonl'
    if mixed.exists():
        for line in mixed.read_text().splitlines():
            record = json.loads(line)
            for field in ('text','transcript_normalized_written'):
                blocked.add(' '.join(re.findall('[а-яёәғқңөұүһі]+',record[field].lower())))
    return blocked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--through',type=int,default=13,choices=range(FIRST,len(SHARDS)))
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    rows = list(map(json.loads,BASE.read_text().splitlines()))
    digest = checksum(BASE)
    if digest != '5a63b1eddf5f03d51e8c47c007155c143ae65308d918b4e8d696cd52e1c5e279':
        raise ValueError('Expected original seven-shard curated manifest')
    initial = len(rows)
    # Include the four hand-excluded recordings in the duplicate screen.
    original = list(map(json.loads,(OUT/'train.jsonl').read_text().splitlines()))
    seen = {Path(r['audio']).stem for r in original+rows}
    mixed = OUT/'codeswitch_eval.jsonl'
    if mixed.exists():
        for line in mixed.read_text().splitlines():
            wave, _ = sf.read(OUT/json.loads(line)['audio'],dtype='int16')
            key = hashlib.sha256(wave.tobytes()).hexdigest()
            if key in seen:
                raise ValueError('Evaluation audio present in original collection')
            seen.add(key)
    ids = {r['id'] for r in original+rows}
    blocked = held_texts()
    counts = {'curated':initial}
    rejects = Counter()
    for name in list(SHARDS)[FIRST:args.through+1]:
        path = get_file(name, URL, SHARDS[name])
        start = len(rows)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if row['uttID'] in ids:
                    rejects['duplicate ID'] += 1
                    continue
                label = ' '.join((row['text'] or '').lower().split())
                if not re.fullmatch('[а-яёәғқңөұүһі ]+',label):
                    rejects['check transcript'] += 1
                    continue
                if label in blocked:
                    rejects['evaluation prompt'] += 1
                    continue
                row['text'] = label
                result = clean(row,seen)
                if isinstance(result,str):
                    rejects[result] += 1
                    continue
                ids.add(result['id'])
                result['shard'] = name
                rows.append(result)
        counts[name] = len(rows)-start
        print(name,counts[name],round(sum(r['seconds'] for r in rows)/3600,2),'hours',flush=True)
    if any(r['split'] != 'train' for r in rows):
        raise ValueError('Unexpected split')
    verify(rows)
    extra = rows[initial:]
    stats = dict(hours=sum(r['seconds'] for r in rows)/3600, clips=len(rows),
                 added_hours=sum(r['seconds'] for r in extra)/3600,added_clips=len(extra),
                 goal=100, rejected=dict(rejects), by_shard=counts, base_sha256=digest)
    if checksum(BASE)!=digest:
        raise ValueError('Base changed during expansion')
    write('train_added.jsonl',encode(extra))
    write('train_expanded.jsonl',encode(rows))
    stats['manifest_sha256']=checksum(OUT/'train_expanded.jsonl')
    write('expanded.json',json.dumps(stats,indent=2))
    template=(HERE/'template.html').read_text().replace('Review clips','Review new clips')
    template=template.replace('Quality checks',f"{len(extra):,} new clips · {stats['added_hours']:.2f} hours added")
    samples=extra[::max(1,len(extra)//20)][:20]
    write('expanded.html',template.replace('STATS_JSON',json.dumps(stats)).replace(
        'SAMPLES_JSON',json.dumps(samples,ensure_ascii=False).replace('<','\\u003c')))
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
