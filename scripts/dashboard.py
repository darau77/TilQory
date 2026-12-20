"""Create a standalone HTML report from verified local results."""
import html,json,sys
from pathlib import Path

folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path("work/corpus")
data=json.loads((folder/"verified.json").read_text())
stats=json.loads((folder/"stats.json").read_text())
counts=stats["counts"]
fmt=lambda n:f"{n:,}"
def bars(items,total):
    return "".join(f'<section><span>{html.escape(k)}</span><strong>{fmt(v)} · {v/total:.1%}</strong></section><meter min="0" max="{total}" value="{v}"></meter>' for k,v in sorted(items.items(),key=lambda x:-x[1]))
reasons="".join(f'<section><span>{html.escape(k.replace("_"," "))}</span><strong>{fmt(v)}</strong></section>' for k,v in counts.items() if k not in ("seen","kept","tokens","repeated_paragraphs"))
(folder/"report.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>TilQory • First collection</title>
<style>
body{{margin:auto;max-width:850px;background:#f3f4ee;color:#123c37;font:16px/1.6 system-ui;padding:4vw}}
header,section{{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}}
header{{letter-spacing:.12em;font-size:13px;font-weight:700;border-bottom:1px solid;padding-bottom:16px}}
h1{{font-size:clamp(36px,8vw,74px);letter-spacing:-.05em;margin:28px 0 0;line-height:1.2}}
article{{background:white;padding:24px;border-radius:16px;margin:16px 0}}
h2{{margin:0 0 14px;font-size:20px}}meter{{width:100%;height:16px;margin-bottom:12px}}
meter::-webkit-meter-optimum-value{{background:#098275}}strong{{font-variant-numeric:tabular-nums}}
a{{color:#076b60}}small{{font-size:14px}}
</style><header><span>TILQORY / 01</span><span>TRAINING SPLIT · LOCAL</span></header>
<h1>{fmt(data['tokens'])} tokens</h1>
<p>{fmt(data['rows'])} documents retained from {fmt(counts['seen'])} screened · {data['rows']/counts['seen']:.1%} retention</p>
<article><h2>Tokens by source</h2>{bars(data['source_tokens'],data['tokens'])}
<small>Processed in source order until the {fmt(stats['target'])} token target. This is a partial sample of the <a href="https://huggingface.co/datasets/PiotrSty/kazakh-open-corpus">Kazakh Open Corpus</a>.</small></article>
<article><h2>Document exclusions</h2>{reasons}<p>Separately, {fmt(counts.get('repeated_paragraphs',0))} repeated long lines were removed.</p></article>
<article><h2>License labels by document</h2>{bars(data['licenses'],data['rows'])}
<small>Labels inherited from the publisher. Review attribution and usage terms before redistribution.</small></article>
<p>HIP-kazakh-64k · No special tokens · Exact normalized document checks · Cyrillic language screen</p></html>""")
