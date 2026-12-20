"""Run with Python 3.9+ from a writable directory. Fetch public training samples only."""
import pathlib,json,subprocess,concurrent.futures,csv,unicodedata,collections
sources={'PiotrSty/kazakh-open-corpus':1344670,'kurumikz/Cleaned-Kazakh-Wikipedia':228810,'Abzalbek89/corpus_clean':1502583}
cache=pathlib.Path('work')
cache.mkdir(exist_ok=True)
def get(pair):
 n,i=pair
 p=cache/(n.split('/')[0]+(str(i) if i else '')+'.json')
 offset=i*(sources[n]-100)//9
 url=f'https://datasets-server.huggingface.co/rows?dataset={n}&config=default&split=train&offset={offset}&length=100'
 if not p.exists():
  data=subprocess.check_output(['curl','-fsSL','--retry','1','--max-time','30',url])
  json.loads(data)
  p.write_bytes(data)
 d=json.loads(p.read_bytes())
 assert d['num_rows_total']==sources[n] and len(d['rows'])==100
 return n,[r['row']['text'] for r in d['rows'] if not r['truncated_cells']]
seen=set()
grams=set()
prior=set()
last=None
stats=collections.defaultdict(collections.Counter)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
 for n,batch in pool.map(get,[(s,i) for s in sources for i in range(10)]):
  if last!=n:prior=grams.copy();last=n
  for raw in batch:
   words=unicodedata.normalize('NFC',raw).casefold().split()
   if not words:continue
   t=' '.join(words)
   g={tuple(words[j:j+12]) for j in range(len(words)-11)}
   stats[n].update(rows=1,words=len(words),exact=int(t in seen),shared12=int(bool(g&grams)),cross=int(bool(g&prior)),new_words=len(words) if t not in seen else 0)
   seen.add(t)
   grams.update(g)
with open('sample-results.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['Dataset','Complete nonempty rows','Whitespace words','Exact repeats','Rows sharing a 12-word sequence with any earlier row','Rows sharing 12 words with an earlier dataset','Words after exact deduplication'])
 for n,c in stats.items():print(n,c);w.writerow([n,*c.values()])
