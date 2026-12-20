"""Check the completed Parquet file against its dashboard and sample its token counts."""
import collections
import json
import sys
from pathlib import Path
from collect import HIP, fetch, key, pq, Tokenizer

def verify(folder):
    report=json.loads((folder/"stats.json").read_text())
    tok=Tokenizer.from_file(str(fetch("hip.json","PiotrSty/HIP-kazakh-64k/resolve/main/tokenizer.json",HIP)))
    sources=collections.Counter()
    licenses=collections.Counter()
    totals=collections.Counter()
    seen=set()
    tokens=0
    for batch in pq.ParquetFile(folder/"train.parquet").iter_batches(batch_size=2048):
        for i,row in enumerate(batch.to_pylist()):
            digest=key(row["text"])
            if (digest in seen or digest.hex()!=row["normalized_sha256"] or
                not row["license"] or row["split"]!="train" or row["tokens"]<=0):
                raise ValueError(row["id"])
            if i==0 and len(tok.encode(row["text"],add_special_tokens=False).ids)!=row["tokens"]:
                raise ValueError("Token count mismatch")
            seen.add(digest)
            sources[row["source"]]+=1
            totals[row["source"]]+=row["tokens"]
            licenses[row["license"]]+=1
            tokens+=row["tokens"]
    if (len(seen)!=report["counts"]["kept"] or tokens!=report["counts"]["tokens"]
        or sources!=report["documents_by_source"]):
        raise ValueError("Report mismatch")
    print(json.dumps(dict(rows=len(seen),tokens=tokens,source_tokens=totals,
                          licenses=licenses),indent=2))

if __name__=="__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "work/corpus"))
