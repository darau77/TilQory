"""TilQory v0.1. Run from repository root."""
import argparse, collections, hashlib, html, json, re, subprocess, unicodedata
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from lingua import Language, LanguageDetectorBuilder
from tokenizers import Tokenizer

ROOT = Path("work")
DATASET = "PiotrSty/kazakh-open-corpus"
TRAIN = "acca1fa1f094388dd1bca3f85c52d9a5ae45ad379fe473155fc5bcdb18b03613"
HIP = "cf61d6e37a1ff82676be4aaef3971bc4a8e9df96115c7cc267c28e349778bf57"
detector = LanguageDetectorBuilder.from_languages(
    Language.KAZAKH, Language.RUSSIAN, Language.ENGLISH,
    Language.TURKISH, Language.MONGOLIAN).with_low_accuracy_mode().build()

def fetch(name, repo, expected):
    path = ROOT / name
    tmp = path if path.exists() else path.with_suffix(".partial")
    if tmp != path:
        subprocess.run(["curl","-fsSL","--retry","3","-C","-",
                        "https://huggingface.co/"+repo,"-o",str(tmp)],check=True)
    digest = hashlib.sha256()
    with tmp.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            digest.update(chunk)
    if digest.hexdigest()!=expected:
        raise ValueError(f"Unexpected checksum for {tmp}. Inspect the source version.")
    if tmp != path:
        tmp.replace(path)
    return path

def clean(raw):
    text = unicodedata.normalize("NFC",html.unescape(raw))
    text = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"</?[a-zA-Z][^<>\n]{0,300}>|[\x00-\x09\x0b-\x1f\u200b]", " ", text)
    return "\n".join(filter(None,(" ".join(p.split()) for p in text.splitlines())))

def key(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()

def screen(text):
    if len(text)<100 or text.count(" ")<9:
        return "short"
    if text.count("http")*100>len(text) or re.search(r"(.)\1{14}",text):
        return "noise"
    sample=text[:1200]
    if not re.search("[әғқңөұүһі]",sample,re.I) or detector.detect_language_of(sample)!=Language.KAZAKH:
        return "language"
    return ""

def batches(sample):
    if sample:
        for path in sorted(ROOT.glob("PiotrSty*.json")):
            yield [r["row"] for r in json.loads(path.read_text())["rows"] if not r["truncated_cells"]]
    else:
        path=fetch("train.parquet","datasets/"+DATASET+"/resolve/main/data/train.parquet",TRAIN)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield batch.to_pylist()

def report(out,stats,sources,target):
    summary=dict(dataset=DATASET,split="train",tokenizer="HIP-kazakh-64k",target=target,
                 counts=dict(stats),documents_by_source=dict(sources))
    (out/"stats.json").write_text(json.dumps(summary,indent=2))
    rows="".join(f"<tr><td>{html.escape(k)}</td><td>{v:,}</td></tr>" for k,v in sources.most_common())
    (out/"index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>TilQory</title>
    <style>body{{max-width:740px;margin:6% auto;font:18px system-ui;color:#163747;padding:20px}}
    td{{padding:8px;border-bottom:1px solid #ddd}}td+td{{text-align:right}}table,progress{{width:100%;accent-color:teal}}</style>
    <b>TILQORY / TRAIN • HIP-kazakh-64k</b><h1>{stats['tokens']:,} tokens</h1>
    <progress value="{stats['tokens']}" max="{target}"></progress>
    <p>Target {target:,} · {stats['kept']:,} retained of {stats['seen']:,} documents</p>
    <h2>Documents by source</h2><table>{rows}</table><a href="stats.json">Full counts</a>""")

def run(target,sample):
    out=ROOT/("pilot" if sample else "corpus")
    out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(fetch("hip.json","PiotrSty/HIP-kazakh-64k/resolve/main/tokenizer.json",HIP)))
    docs,paras=set(),set()
    stats,sources=collections.Counter(),collections.Counter()
    tmp=out/"train.tmp"
    writer=None
    try:
        for batch in batches(sample):
            accepted=[]
            for r in batch:
                stats["seen"]+=1
                text=clean(r["text"])
                reason=screen(text) if r.get("license") else "missing_license"
                if reason or key(text) in docs:
                    stats[reason or "duplicate"]+=1
                    continue
                local=set()
                lines=[]
                for p in text.splitlines():
                    if len(p)>=200:
                        h=key(p)
                        if h in paras or h in local:
                            stats["repeated_paragraphs"]+=1
                            continue
                        local.add(h)
                    lines.append(p)
                result="\n".join(lines)
                if result!=text and (screen(result) or key(result) in docs):
                    stats["duplicate_residue"]+=1
                    continue
                docs.update([key(text),key(result)])
                paras.update(local)
                accepted.append(dict(dataset=DATASET,split="train",id=str(r["id"]),source=r["source"],
                    url=r.get("url") or "",license=r["license"],text=result,normalized_sha256=key(result).hex()))
            if not accepted:
                continue
            for r,e in zip(accepted,tok.encode_batch([r["text"] for r in accepted],add_special_tokens=False)):
                r["tokens"]=len(e.ids)
                stats["tokens"]+=r["tokens"]
                sources[r["source"]]+=1
            stats["kept"]+=len(accepted)
            table=pa.Table.from_pylist(accepted)
            if writer is None:
                writer=pq.ParquetWriter(tmp,table.schema,compression="zstd")
            writer.write_table(table)
            report(out,stats,sources,target)
            if stats["tokens"]>=target:
                break
    finally:
        if writer is not None:
            writer.close()
    if not writer or pq.ParquetFile(tmp).metadata.num_rows!=stats["kept"]:
        raise ValueError("No usable rows or invalid output")
    tmp.replace(out/"train.parquet")
    print(stats)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--target",type=int,default=100_000_000)
    cli.add_argument("--sample",action="store_true")
    args=cli.parse_args()
    run(args.target,args.sample)
