"""Prepare Kazakh interview audio with translated captions for review only."""
from conversation import CACHE, HERE, OUT, Recognizer, clean, fetch, write, encode
from expand import verify
import hashlib
import io
import json
from pathlib import Path
import tarfile

import soundfile as sf
import torch

VIDEO = 'ygFnZxQRIj4'


def main():
    torch.set_num_threads(4)
    model = Recognizer(OUT.parent/'nemo/kkr.nemo')
    hashes = json.loads((HERE/'yodas.json').read_text())[0]
    path = fetch(CACHE/'a0.tar.gz','audio/00000000.tar.gz',hashes['audio'])
    seen = {Path(json.loads(l)['audio']).stem for manifest in ('train','train_expanded','ksc2_review')
            for l in (OUT/(manifest+'.jsonl')).open()}
    for line in (OUT/'codeswitch_eval.jsonl').open():
        record = json.loads(line)
        if VIDEO in record['audio_source_link']:
            raise ValueError('Evaluation video')
        wave,_ = sf.read(OUT/record['audio'],dtype='int16')
        seen.add(hashlib.sha256(wave.tobytes()).hexdigest())
    rows = []
    with tarfile.open(path,'r|gz') as ar:
        for m in ar:
            key = Path(m.name).stem
            if not m.isfile() or not key.startswith(VIDEO+'-') or m.size>2000000:
                continue
            raw = ar.extractfile(m).read()
            wave,s = sf.read(io.BytesIO(raw),dtype='float32')
            if s!=16000 or wave.ndim!=1:
                continue
            text = model.decode(torch.from_numpy(wave))
            row = clean(dict(uttID='yo-'+key,text=text,audio={'bytes':raw}),seen)
            if isinstance(row,str):
                continue
            _,idx,start,end = key.rsplit('-',3)
            row.update(video=VIDEO,source='espnet/yodas',split='review',start=int(start)/100,
                       end=int(end)/100,label='FastConformer draft',index=int(idx))
            rows.append(row)
    rows.sort(key=lambda x:x['index'])
    verify(rows)
    write('interview_draft.jsonl',encode(rows))
    print(len(rows),sum(r['seconds'] for r in rows)/60,'minutes')


if __name__=='__main__':
    main()
