"""Compare repetition control on the pilot split."""
from speech import load, samples, encode, evaluate, json, Path

rows = samples()[:12]
results = {}
for directory in ["base", "model"]:
    p, m = load(directory)
    m.generation_config.no_repeat_ngram_size = 4
    states = encode(p, m, [r[2] for r in rows])
    results[directory] = evaluate(p, m, states, rows)
Path("comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
