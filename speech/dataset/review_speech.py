"""Build an offline listening queue. Never modify training manifests."""
import csv
import re
import json
from collections import Counter
from expand import HERE, OUT, verify, write, encode


def build():
    with (HERE/'slang.tsv').open() as f:
        terms = list(csv.DictReader(f, delimiter='\t'))
    assert len({t['form'] for t in terms}) == len(terms)
    rows = {}
    for name in ('interview_draft', 'conversation_review'):
        for line in (OUT/(name+'.jsonl')).read_text().splitlines():
            r = json.loads(line)
            r.setdefault('label', 'Caption • language unverified')
            rows.setdefault(r['audio'], r)
    extra = OUT/'dialogue_review.jsonl'
    if extra.exists():
        for line in extra.open():
            r=json.loads(line)
            assert r['audio'] not in rows
            rows[r['audio']]=r
    items = list(rows.values())
    verify(items)
    checked = {35:'speaker change',39:'overlap',57:'unclear boundary',
               81:'clipped onset',111:'uncertain ending',132:'clipped onset',
               258:'speaker change',264:'uncertain wording',339:'unclear boundary',
               414:'clipped onset',463:'overlap'}
    clear = {58,151,152,158,207,276,297,298,299,315,338,389,395,424,449}
    for r in items:
        if r.get('video')=='teZw4ENXxQo' and int(r['id'].rsplit('-',3)[1]) in (0,10,11):
            r['caution']='background music'
        if r.get('video')=='ygFnZxQRIj4' and 'index' in r:
            if r['index'] in clear:
                r['listened']=True
            if r['index'] in checked:
                r['caution']=checked[r['index']]
    seed = OUT/'conversation_seed.jsonl'
    if seed.exists():
        for line in seed.open():
            old=json.loads(line)
            target=rows[old['audio']]
            assert target['id']==old['id']
            target.update(listened=True, suggested=old['text'])
    shortlist = [dict(r, text=r.get('suggested',r['text']), draft=r['text'],
                      label='AI listening check, pending human verification')
                 for r in items if r.get('listened')]
    verify(shortlist)
    write('listening_shortlist.jsonl', encode(shortlist))
    write('listening_flags.jsonl', encode([r for r in items if r.get('caution')]))
    queue = OUT/'listen_first.jsonl'
    if queue.exists():
        priority = {json.loads(line)['audio'] for line in queue.open()}
        for r in items:
            r['priority'] = r['audio'] in priority and not r.get('caution')
    for name in ('train_expanded', 'train', 'ksc2_review', 'codeswitch_eval'):
        for line in (OUT/(name+'.jsonl')).read_text().splitlines():
            if json.loads(line)['audio'] in rows:
                raise ValueError('Existing audio in review queue')
    hits = Counter()
    for r in items:
        text = ' '+ ' '.join(re.findall('[а-яёәғқңөұүһі]+',r['text'].lower()))+' '
        r['matches'] = [t['form'] for t in terms if ' '+t['form']+' ' in text]
        hits.update(r['matches'])
    write('phrase_candidates.jsonl', encode([r for r in items if r['matches']]))
    data = json.dumps([items, terms, hits], ensure_ascii=False).replace('<', r'\u003c')
    write('conversation.html', PAGE.replace('DATA_HERE', data))
    print(len(items), sum(r['seconds'] for r in items)/60, hits)


PAGE = """<!doctype html><meta charset="utf-8"><title>TilQory • Listening review</title>
<style>body{max-width:850px;margin:4% auto;padding:1em;font:17px system-ui;color:#163341}
button,input,select{font:inherit;padding:.4em;margin:3px}article{border-top:1px solid #aac;padding:16px 0}
small{color:#406476}audio{display:block;width:100%;margin-top:12px}summary,button{cursor:pointer}</style>
<h1>TilQory • Listening review</h1>
<p>Drafts only. Check the language, wording and speaker overlap before accepting a label.
Counts show text matches, including ambiguous uses.</p>
<details><summary>Vocabulary • choose a phrase to filter</summary><div id="terms"></div></details>
<p><input id="query" placeholder="Whole word or phrase"><select id="source">
<option value="listened">AI shortlist</option><option value="caution">Flagged by listening</option><option value="">All clips</option><option value="priority">Listen first</option><option>FastConformer</option><option>Caption</option><option value="KSC2">KSC2 vocabulary</option></select>
<button id="reset">Clear</button></p><button id="save">Export decisions (0)</button>
<small>Edits stay in this tab. Export before closing.</small><div id="count"></div><main></main><button id="more">Show more</button>
<script>
const [rows,terms,hits]=DATA_HERE;
const el=id=>document.getElementById(id), q=el('query'), s=el('source'), list=document.querySelector('main');
function add(parent,tag,text){
 const x=document.createElement(tag); x.textContent=text; parent.append(x); return x;
}
const decisions=new Map();
el('save').onclick=()=>{
 if(!decisions.size)return;
 const data=Array.from(decisions.values(),r=>JSON.stringify(r)).join(String.fromCharCode(10));
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([data],{type:'application/x-ndjson'}));
 link.download='listening_decisions.jsonl';link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),10000);
};
let filtered,offset;
function more(){
 for(const r of filtered.slice(offset,offset+15)){
  const a=add(list,'article',r.text);
  add(a,'br',''); add(a,'small',[r.label,r.id,r.matches.join(', ')].join(' • '));
  const player=add(a,'audio','');player.controls=true;player.preload='none';player.src=r.audio;
  if(r.caution)add(a,'p',r.caution);
  const edit=add(a,'textarea','');edit.style.width='97%';edit.style.font='inherit';
  edit.value=decisions.get(r.id)?.text??r.suggested??r.text;
  const choice=add(a,'select','');
  for(const value of ['Pending','Accept','Reject'])add(choice,'option',value);
  choice.value=decisions.get(r.id)?.decision||'Pending';
  function update(){
   if(!edit.value.trim()&&choice.value==='Accept')choice.value='Pending';
   decisions.set(r.id,{id:r.id,audio:r.audio,draft:r.text,text:edit.value.trim(),decision:choice.value});
   el('save').textContent='Export decisions ('+decisions.size+')';
  }
  edit.oninput=()=>{if(choice.value==='Accept')choice.value='Pending';update()};
  choice.onchange=update;
 }
 offset+=15;el('more').hidden=offset>=filtered.length;
}
function refresh(){
 const term=q.value.trim().toLowerCase();
 filtered=rows.filter(r=>(['priority','listened','caution'].includes(s.value)?r[s.value]:r.label.startsWith(s.value))&&(!term||(' '+r.text.toLowerCase().replace(/[^а-яёәғқңөұүһі]+/g,' ').trim()+' ').includes(' '+term+' ')));
 list.replaceChildren();el('count').textContent=filtered.length+' clips';offset=0;more();
}
for(const t of terms){
 const box=add(el('terms'),'div','');
 add(box,'button',t.form+' ('+(hits[t.form]||0)+')').onclick=()=>{q.value=t.form;s.value='';refresh()};
 add(box,'small',t.category+' • '+t.meaning_kk+' • '+t.example+' • '+t.source);
}
el('more').onclick=more;el('reset').onclick=()=>{q.value=s.value='';refresh()};
q.oninput=s.onchange=refresh;refresh();
</script>"""

if __name__ == '__main__':
    build()
