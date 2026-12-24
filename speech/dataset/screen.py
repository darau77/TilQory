"""Prioritize caption checks without accepting model output as ground truth."""
from collections import Counter
import json
import re

from expand import OUT, encode, verify, write

# Source-level precautions based on earlier listening and caption review.
TRANSLATION = {'2l07paFQOty','Awgw1j51270','SIg7dzg4b0Y','bqdV_OGczZQ'}
POSSIBLE_MUSIC = {'vDWglNihSAg','zBL9A2eeEKM','3iAl69ANT_U'}


def reason(row, counts):
    if 'prediction' not in row:
        return 'model_only'
    if row['video'] in TRANSLATION:
        return 'possible_translation'
    if row['video'] in POSSIBLE_MUSIC:
        return 'possible_music'
    if counts[row['text']] > 1:
        return 'repeated_caption'
    if re.search('[0-9a-zA-Z]', row['caption']):
        return 'check_normalization'
    if row['text'] != row['prediction']:
        return 'caption_disagreement'
    return 'listen_first'


def main():
    unique = {}
    for name in ('interview_draft','conversation_review'):
        for line in (OUT/(name+'.jsonl')).open():
            row = json.loads(line)
            unique.setdefault(row['audio'],row)
    rows = list(unique.values())
    verify(rows)
    counts = Counter(r['text'] for r in rows)
    for row in rows:
        row['screen'] = reason(row,counts)
        assert row['split']=='review'
    first = [r for r in rows if r['screen']=='listen_first']
    hold = [r for r in rows if r['screen']!='listen_first']
    assert len(first)+len(hold)==len(unique)
    write('listen_first.jsonl',encode(first))
    write('hold.jsonl',encode(hold))
    stats = dict(counts=Counter(r['screen'] for r in rows),
                 priority_seconds=round(sum(r['seconds'] for r in first),2))
    write('screen.json',json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    main()
