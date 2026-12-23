"""Separate evaluation and provenance-review manifests. Never merge into training."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
from expand import CACHE, OUT, checksum, clean, encode, get_file, json, pq, sf, subprocess, verify, write
from collections import Counter

MIXED = 'Tim2190/kazakh-codeswitch-asr'
REV = '753d6640b4b02daf6bb73307a8572c2a710c203e'
BASE = f'https://huggingface.co/datasets/{MIXED}/resolve/{REV}/'
KSC2 = 'https://huggingface.co/datasets/diaslmb/KSC2/resolve/916e65e49f4659c144c618c479fb9f035ea82b89/data/'


def mixed():
    tree = json.loads(subprocess.check_output(['curl','-fsSL','--retry','3',
        f'https://huggingface.co/api/datasets/{MIXED}/tree/{REV}/audio']))
    hashes = {item['path']:item['lfs']['oid'] for item in tree}
    meta = subprocess.check_output(['curl','-fsSL','--retry','3',BASE+'metadata.csv'])
    rows = list(csv.DictReader(io.StringIO(meta.decode('utf-8-sig'))))

    def one(row):
        rel = row['file_name']
        name = Path(rel).name
        if rel != 'audio/'+name or name != row['audio_id']+'.wav':
            raise ValueError(rel)
        src = get_file(name, BASE+'audio/', hashes[rel])
        dest = CACHE/(name+'.mono.wav')
        if not dest.exists():
            tmp = CACHE/(name+'.tmp.wav')
            subprocess.run(['afconvert','-f','WAVE','-d','LEI16@16000','-c','1',
                            str(src),str(tmp)],check=True)
            tmp.replace(dest)
        info = sf.info(dest)
        if info.samplerate!=16000 or info.channels!=1 or not 0<info.duration<31:
            raise ValueError(dest)
        return dict(row,source=MIXED,split='evaluation',text=row['transcript_verbatim'],
                    audio=str(dest.relative_to(OUT)),seconds=info.duration)

    with ThreadPoolExecutor(4) as pool:
        records=list(pool.map(one,rows))
    if len(records)!=31 or len({r['audio_id'] for r in records})!=31:
        raise ValueError('Unexpected benchmark manifest')
    write('codeswitch_eval.jsonl',encode(records))
    print('Evaluation:',len(records),sum(r['seconds'] for r in records),'seconds',flush=True)


def review():
    src = get_file('train-00000-of-00099.parquet', KSC2,
                   'fcdff5a49968a8339777a0982b301955d26055a7c903b2f5b0d3c85a02999162')
    rows, rejects = [],Counter()
    seen = {Path(json.loads(line)['audio']).stem for name in ('train.jsonl','train_expanded.jsonl')
            if (OUT/name).exists() for line in (OUT/name).read_text().splitlines()}
    for batch in pq.ParquetFile(src).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            row['uttID']='ksc2-review-'+row['audio']['path']
            r=clean(row,seen)
            if isinstance(r,str):
                rejects[r]+=1
            else:
                r.update(source='diaslmb/KSC2',split='review')
                rows.append(r)
    verify(rows)
    write('ksc2_review.jsonl',encode(rows))
    print('Review:',len(rows),sum(r['seconds'] for r in rows)/3600,'hours',rejects)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    mixed()
    review()
