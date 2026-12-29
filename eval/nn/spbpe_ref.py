#!/usr/bin/env python3
"""eval/nn/spbpe_ref.py — development only, never shipped (plan 8.7a).

Hugging Face's own token ids (the `tokenizers` package in the dev venv) for a file of texts, for
eval/nn/gen_spbpe_fixture.lua and for checks of luamemo.nn.spbpe against a model's real tokenizer.json:

  ~/.local/share/luamemo/dev-venv/bin/python -I eval/nn/spbpe_ref.py TOKENIZER.json TEXTS text|read

TEXTS: UTF-8 texts separated by NUL bytes. text: a special token written in a text is text like any other; read: it is
that token. One line per text on stdout: its ids, separated by spaces, nothing added before or after. With no TEXTS and
no mode it prints the package's version.
"""
import sys

import tokenizers


def main():
    if len(sys.argv) == 2:
        print(tokenizers.__version__)
        return
    if len(sys.argv) != 4 or sys.argv[3] not in ("text", "read"):
        sys.exit(__doc__)
    tok = tokenizers.Tokenizer.from_file(sys.argv[1])
    tok.encode_special_tokens = sys.argv[3] == "text"
    with open(sys.argv[2], "rb") as f:
        texts = [t.decode("utf-8") for t in f.read().split(b"\0")]
    for e in tok.encode_batch(texts, add_special_tokens=False):
        print(*e.ids)


main()
