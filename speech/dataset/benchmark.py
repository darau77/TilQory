"""Compare FastConformer on fixed read and mixed-language references."""
import io
import json
import re
import tarfile
import time
from pathlib import Path

import soundfile as sf
import torch
from conversation import Recognizer, OUT, HERE, distance, write


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', text.casefold()))


def scores(rows, field):
    totals = {}
    for unit in ('word', 'character'):
        edits = count = 0
        for row in rows:
            a, b = normalize(row[field]), normalize(row['prediction'])
            if unit == 'word':
                a, b = a.split(), b.split()
            edits += distance(a, b)
            count += len(a)
        totals[unit] = dict(edits=edits, total=count, percent=round(100*edits/count, 2))
    return totals


def evaluate(model, rows, fields, beam):
    elapsed = duration = 0
    for row in rows:
        wave, rate = sf.read(row.pop('path'), dtype='float32')
        if rate != 16000 or wave.ndim != 1:
            raise ValueError(row['id'])
        duration += len(wave)/rate
        start = time.perf_counter()
        row['prediction'] = model.decode(torch.from_numpy(wave), beam=beam)
        elapsed += time.perf_counter()-start
    return dict(clips=len(rows), seconds=round(duration,2), decode_seconds=round(elapsed,2),
                scores={k:scores(rows,k) for k in fields})


def main():
    torch.set_num_threads(4)
    data = HERE.parent/'data'
    refs = dict(json.loads((data/'v02/baselines.json').read_text())['refs'])
    waves = {}
    with tarfile.open(data/'dev.tar.gz','r|gz') as archive:
        for member in archive:
            key = Path(member.name).name
            if member.isfile() and key in refs:
                waves[key] = archive.extractfile(member).read()
                if len(waves)==len(refs):
                    break
    mixed = [json.loads(line) for line in (OUT/'codeswitch_eval.jsonl').open()]
    assert len(waves)==12 and len(mixed)==31
    model = Recognizer(OUT.parent/'nemo/kkr.nemo')
    report = {}
    for mode in ('greedy','beam'):
        read = [dict(id=k,text=v,path=io.BytesIO(waves[k])) for k,v in refs.items()]
        switch = [dict(r,path=OUT/r['audio']) for r in mixed]
        report[mode] = dict(read=evaluate(model,read,['text'],mode=='beam'),
            mixed=evaluate(model,switch,['transcript_verbatim','transcript_normalized_written'],mode=='beam'))
        print(mode,report[mode],flush=True)
        write(mode+'_predictions.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in read+switch))
        write('fastconformer.json',json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
