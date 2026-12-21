#!/bin/bash
set -eu
mkdir -p base data
fetch() {
  if [ ! -s "$2" ]; then
    curl -fLsS --retry 3 "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
url=https://huggingface.co/datasets/google/fleurs/resolve/main/data/kk_kz
fetch "$url/dev.tsv" data/dev.tsv
fetch "$url/audio/dev.tar.gz" data/dev.tar.gz &
audio=$!
for file in model.safetensors config.json generation_config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt normalizer.json added_tokens.json; do
  fetch "https://huggingface.co/openai/whisper-tiny/resolve/main/$file" "base/$file"
done
wait "$audio"
