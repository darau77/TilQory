"""Replay the audio spot-check decisions after rebuilding the KSC manifest."""
import csv
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'work/asr'
rows = [json.loads(line) for line in (root/'train.jsonl').open()]
# One first record and one interior record from each of seven shards,
# plus the three lowest and ten highest character rates in the initial run.
reviewed = set("""
5ed899a15482d 5f0bd9f596909 5ee3413113495 5f4e0c2c3ca71 5f48dabe4a5fd 5f12b57f3627e 5f58f7ade574d
5ee1d0ccbd836 5f0eb5c851365 5f0ed632684a7 5f056d2140d3b 5efcdaf4de2e9 5f43863bb289e 5f12cc9043707
5efca404bdf91 5edf2af85a359 5edf2abb48a34 5f3e82391e0be 5f30cd526ca33 5f507092955a3
5f59f267a93c5 5f50744f37619 5f11f53814963 5f435ab99e1da 5f4cb2be8b6af 5f4359f32e419 5f51e0aeb7620
""".split())
hold = {
    '5f30cd526ca33': 'Audio stops after экранға шығып. Final phrase missing.',
    '5f11f53814963': 'Dropout and incomplete ending around ұйқысы келмейді.',
    '5f59f267a93c5': 'Final word келген sounds cut short. Check before use.',
    '5edf2abb48a34': 'Long pauses and extra background voice after the sentence.',
}
notes = {
    '5efca404bdf91': 'Long trailing silence.',
    '5edf2af85a359': 'Long trailing silence.',
    '5f0bd9f596909': 'Long trailing silence.',
    '5f3e82391e0be': 'Brief restart near тіреуішке.',
    '5f0ed632684a7': 'Hesitation and restart near жазғырғаны.',
}
fixed = '5f48dabe4a5fd'
ids = {r['id'] for r in rows}
if len(ids) != len(rows) or len({r['audio'] for r in rows}) != len(rows):
    raise ValueError('Duplicate ID or audio path')
if not reviewed <= ids:
    raise ValueError('Rebuild the initial seven training shards before replaying this review')
kept, log = [], []
for r in rows:
    uid, original = r['id'], r['text']
    if not re.fullmatch('[а-яёәғқңөұүһі]+(?: [а-яёәғқңөұүһі]+)*', original):
        raise ValueError(f'Check text for {uid}')
    action, note = 'keep', notes.get(uid, '')
    if uid == fixed:
        if original.count('ұш мың') != 1:
            raise ValueError('Check revised source before applying correction')
        r = dict(r, text=original.replace('ұш мың', 'үш мың'))
        action, note = 'correct', 'Spoken number is үш мың.'
    if uid in hold:
        action, note = 'hold', hold[uid]
    else:
        kept.append(r)
    if uid in reviewed:
        log.append([uid, action, note, original, r['text'] if action != 'hold' else '', r['audio']])

with (root/'review.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['id','decision','note','original','training_text','audio'])
    writer.writerows(log)
temp = root/'train_curated.tmp'
temp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in kept))
temp.replace(root/'train_curated.jsonl')
print(f'{len(rows)} screened, {len(rows)-len(set(r["text"] for r in rows))} repeated text occurrences beyond first')
print(f'{len(log)} listened to, {len(hold)} held, 1 corrected, {len(kept)} retained, {sum(r["seconds"] for r in kept)/3600:.4f} h')
