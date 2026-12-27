#!/usr/bin/env python3
"""Count how often each token is used in text files, with the tokenizer of a running llama-server.

Writes one line per token, most used first: "<token id> <count>". gguf-py/gguf/scripts/gguf_add_draft_head.py reads
this list. Good texts are the ones the model will write: source code and documentation. In folders, hidden files and
hidden folders are skipped.

Privacy: the whole text of the files is sent to the server at --url. The list has no text, but it shows which tokens the
files use, and so does a model file that is made with it. Saved chats (.jsonl, one message per line) can be counted too,
only the text that the model wrote is used then. Such chats are private: do this only with your own chats and your own
server, and do not share the list or the model file.

usage: token-counts.py --url http://127.0.0.1:8080 --out tokens.txt FILE_OR_DIR...
"""

import argparse
import collections
import json
import sys
import urllib.request
from pathlib import Path

CHUNK = 200_000  # characters per request


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from strings(v)


def session_texts(path):
    for line in path.open(encoding="utf-8", errors="ignore"):
        try:
            message = json.loads(line).get("message") or {}
        except json.JSONDecodeError:
            if line.endswith("\n"):
                raise
            break  # the last line of a chat that is still being written
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "toolCall":
                yield from [part["name"], *part["arguments"], *strings(part["arguments"])]
            else:
                yield part.get("thinking") or part.get("text") or ""


def read_text(path):
    if path.suffix == ".jsonl":
        return "\n".join(session_texts(path))
    data = path.read_bytes()
    return "" if b"\0" in data else data.decode(errors="ignore")  # no binary files


def files_in(root):
    if not root.is_dir():
        return [root]
    return sorted(path for path in root.rglob("*")
                  if path.is_file() and not any(part.startswith(".") for part in path.relative_to(root).parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files",   type=Path, nargs="+", help="text files, saved chats (.jsonl, see Privacy above) or folders of them")
    parser.add_argument("--url",   default="http://127.0.0.1:8080", help="address of the server that gets the text (default: %(default)s)")
    parser.add_argument("--model", help="model name, needed if the server runs in router mode")
    parser.add_argument("--out",   type=Path, required=True, help="the list to write")
    args = parser.parse_args()

    counts = collections.Counter()
    for root in args.files:
        for path in files_in(root):
            text = read_text(path)
            for i in range(0, len(text), CHUNK):
                body = {"model": args.model, "content": text[i:i + CHUNK], "add_special": False}
                request = urllib.request.Request(args.url + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
                counts.update(json.load(urllib.request.urlopen(request))["tokens"])

    args.out.write_text("".join(f"{token} {count}\n" for token, count in counts.most_common()))

    total = counts.total()
    print(f"{total} tokens, {len(counts)} different", file=sys.stderr)
    for n in (16384, 32768, 65536):
        print(f"the {n} most used are {100 * sum(c for _, c in counts.most_common(n)) / max(total, 1):.2f}% of the text", file=sys.stderr)


if __name__ == "__main__":
    main()
