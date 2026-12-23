"""Build an offline listening queue. Never modify training manifests."""
import csv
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
    items = list(rows.values())
    verify(items)
    for name in ('train_expanded', 'train', 'ksc2_review', 'codeswitch_eval'):
        for line in (OUT/(name+'.jsonl')).read_text().splitlines():
            if json.loads(line)['audio'] in rows:
                raise ValueError('Existing audio in review queue')
    hits = Counter()
    for r in items:
        text = ' '+ ' '.join(r['text'].lower().split())+' '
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
<option value="">All clips</option><option>FastConformer</option><option>Caption</option></select>
<button id="reset">Clear</button></p><div id="count"></div><main></main><button id="more">Show more</button>
<script>
const [rows,terms,hits]=DATA_HERE;
const el=id=>document.getElementById(id), q=el('query'), s=el('source'), list=document.querySelector('main');
function add(parent,tag,text){
 const x=document.createElement(tag); x.textContent=text; parent.append(x); return x;
}
let filtered,offset;
function more(){
 for(const r of filtered.slice(offset,offset+15)){
  const a=add(list,'article',r.text);
  add(a,'br',''); add(a,'small',[r.label,r.id,r.matches.join(', ')].join(' • '));
  const player=add(a,'audio','');player.controls=true;player.preload='none';player.src=r.audio;
 }
 offset+=15;el('more').hidden=offset>=filtered.length;
}
function refresh(){
 const term=q.value.trim().toLowerCase();
 filtered=rows.filter(r=>r.label.startsWith(s.value)&&(!term||(' '+r.text.toLowerCase()+' ').includes(' '+term+' ')));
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
