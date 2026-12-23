"""Screen YODAS captions locally. Keep the original caption, never relabel from ASR."""
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

import soundfile as sf
import torch
from expand import OUT, HERE, checksum, clean, encode, held_texts, write
from tilqory_nemo.recognize import Recognizer

CACHE = OUT.parent/'conversation'
REV = '83736300c8c808580bbd989b778c9a847f32e128'
BASE = f'https://huggingface.co/datasets/espnet/yodas/resolve/{REV}/data/kk000/'


def fetch(path, remote, digest):
    if not path.exists():
        tmp = path.with_suffix('.partial')
        subprocess.run(['curl','-fsSL','--retry','3',BASE+remote,'-o',str(tmp)],check=True)
        if checksum(tmp)!=digest:
            raise ValueError(remote)
        tmp.replace(path)
    if checksum(path)!=digest:
        raise ValueError(path)
    return path


def norm(t):
    return ' '.join(re.findall('[а-яёәғқңөұүһі]+', t.casefold()))


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a):
        prev,row=row,[i+1]
        for j,y in enumerate(b):
            row.append(min(prev[j]+int(x!=y),row[-1]+1,prev[j+1]+1))
    return row[-1]


def main():
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model=Recognizer(OUT.parent/'nemo/kkr.nemo')
    seen=set()
    blocked={norm(x) for x in held_texts()}
    ban={'P8cPGHIjM7o'}
    for line in (OUT/'codeswitch_eval.jsonl').open():
        r=json.loads(line)
        ban.update(re.findall(r'v=([\w-]{11})',r['audio_source_link']))
        wave,_=sf.read(OUT/r['audio'],dtype='int16')
        seen.add(hashlib.sha256(wave.tobytes()).hexdigest())
    for name in ('train','train_expanded','ksc2_review'):
        for line in (OUT/(name+'.jsonl')).open():
            row=json.loads(line)
            seen.add(Path(row['audio']).stem)
            blocked.add(norm(row['text']))
    results=[]
    for i,hashes in enumerate(json.loads((HERE/'yodas.json').read_text())):
        p=fetch(CACHE/f't{i}.json',f'text/{i:08d}.txt',hashes['text'])
        labels=dict(l.split(' ',1) for l in p.read_text().splitlines() if ' ' in l)
        path=fetch(CACHE/f'a{i}.tar.gz',f'audio/{i:08d}.tar.gz',hashes['audio'])
        with tarfile.open(path,'r|gz') as ar:
            for m in ar:
                key=Path(m.name).stem
                if not m.isfile() or key not in labels or key[:11] in ban or m.size>2000000:
                    continue
                text=norm(labels[key])
                if len(text.split())<3 or text in blocked or not re.search('[әғқңөұүһі]',text):
                    continue
                raw=ar.extractfile(m).read()
                row=clean(dict(uttID='yo-'+key,text=text,audio={'bytes':raw}),seen)
                if isinstance(row,str):
                    continue
                wave,_=sf.read(io.BytesIO(raw),dtype='float32')
                hyp=norm(model.decode(torch.from_numpy(wave)))
                cer=distance(text,hyp)/len(text)
                row.update(source='espnet/yodas',video=key[:11],split='review',
                           caption=labels[key],prediction=hyp,cer=round(cer,5))
                results.append(row)
        print(i,len(results),flush=True)
    write('conversation_review.jsonl',encode(results))


if __name__=='__main__':
    main()
