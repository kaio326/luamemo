#!/usr/bin/env python3
"""eval/nn/static_ref.py — development only, never shipped (plan Phase 5.3).

Model2Vec's own vectors (the `model2vec` package in the dev venv) for a JSON Lines file of texts, for
eval/nn/static_check.lua to compare luamemo.embedders.static against:

  ~/.local/share/luamemo/dev-venv/bin/python -I eval/nn/static_ref.py MODEL_DIR TEXTS.jsonl OUT.jsonl [--max-tokens N]

TEXTS.jsonl: one {"text": …} per line (an "id" is carried over when there is one) — e.g. eval/fixtures/wordpiece/
corpus.jsonl. OUT.jsonl: {"i": line number from 1, "id": …, "vector": [...]}. --max-tokens: the cut Model2Vec's
encode applies (default the model's, 512; 0 = none). Real memories stay in luamemo's eval-data/: this script writes
where it is told and prints counts only.
"""
import json
import sys

from model2vec import StaticModel


def main():
    args = sys.argv[1:]
    if len(args) < 3:
        sys.exit(__doc__)
    model_dir, src, dst = args[0], args[1], args[2]
    max_length = "model"
    if "--max-tokens" in args:
        n = int(args[args.index("--max-tokens") + 1])
        max_length = None if n == 0 else n
    model = StaticModel.from_pretrained(model_dir, force_download=False)
    texts, ids = [], []
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts.append(r["text"])
            ids.append(r.get("id"))
    vecs = model.encode(texts) if max_length == "model" else model.encode(texts, max_length=max_length)
    with open(dst, "w", encoding="utf-8") as f:
        for i, (rid, v) in enumerate(zip(ids, vecs), 1):
            f.write(json.dumps({"i": i, "id": rid, "vector": [float(x) for x in v]}) + "\n")
    print("texts %d · dim %d · max_tokens %s" % (len(texts), vecs.shape[1], max_length if max_length != "model" else model.max_length))


if __name__ == "__main__":
    main()
