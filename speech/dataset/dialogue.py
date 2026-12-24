"""Screen additional KSC2 mirror shards for conversational cues, review only."""
import csv
import io
import tarfile
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from expand import HERE, OUT, clean, encode, get_file, held_texts, pq, sf, verify, write
from supplement import KSC2


def norm(text):
    return ' '.join(re.findall('[а-яёәғқңөұүһі]+',text.casefold()))


def main():
    seen = set()
    blocked = {norm(text) for text in held_texts()}
    for name in ('train', 'train_expanded', 'ksc2_review', 'interview_draft',
                 'conversation_review', 'codeswitch_eval'):
        for line in (OUT/(name+'.jsonl')).open():
            r = json.loads(line)
            blocked.add(norm(r['text']))
            if name=='codeswitch_eval':
                wave,_=sf.read(OUT/r['audio'],dtype='int16')
                seen.add(hashlib.sha256(wave.tobytes()).hexdigest())
            else:
                seen.add(Path(r['audio']).stem)
    data = HERE.parent/'data'
    refs = dict(json.loads((data/'v02/baselines.json').read_text())['refs'])
    with tarfile.open(data/'dev.tar.gz','r|gz') as archive:
        for member in archive:
            key = Path(member.name).name
            if member.isfile() and key in refs:
                wave,_=sf.read(io.BytesIO(archive.extractfile(member).read()),dtype='int16')
                seen.add(hashlib.sha256(wave.tobytes()).hexdigest())
                blocked.add(norm(refs.pop(key)))
                if not refs:
                    break
    if refs:
        raise ValueError('Missing read benchmark audio')
    terms = {r['form']:r['category'] for r in csv.DictReader((HERE/'slang.tsv').open(),delimiter='\t')}
    sizes = {len(t.split()) for t in terms}
    rows, rejects = [], Counter()
    for name,digest in json.loads((HERE/'dialogue_shards.json').read_text()).items():
        path = get_file(name,KSC2,digest)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for record in batch.to_pylist():
                text=norm(record['text'] or '')
                if not text or text in blocked:
                    rejects['empty or repeated text']+=1
                    continue
                tokens=text.split()
                matches = sorted({p for k in sizes for i in range(len(tokens)-k+1)
                                  if (p:=' '.join(tokens[i:i+k])) in terms})
                if not matches:
                    rejects['no vocabulary match']+=1
                    continue
                record['uttID']='dialogue-'+name[6:11]+'-'+record['audio']['path']
                r=clean(record,seen)
                if isinstance(r,str):
                    rejects[r]+=1
                    continue
                blocked.add(text)
                r.update(source='diaslmb/KSC2',shard=name,split='review',speaker=record['speaker'],
                         matches=matches,label='KSC2 mirror • unconfirmed context')
                rows.append(r)
        print(name,len(rows),flush=True)
    verify(rows)
    rows.sort(key=lambda r:-len(r['matches']))
    ambiguous = [r for r in rows if r['matches']==['да']]
    write('ambiguous_da.jsonl',encode(ambiguous))
    rows = [r for r in rows if r['matches']!=['да']]
    write('dialogue_review.jsonl',encode(rows))
    stats=dict(ambiguous_da=len(ambiguous),clips=len(rows),hours=round(sum(r['seconds'] for r in rows)/3600,4),
               rejects=rejects,hits=Counter(t for r in rows for t in r['matches']))
    write('dialogue_stats.json',json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    print(len(rows),stats['hours'],len(stats['hits']),rejects)


if __name__=='__main__':
    main()
