"""Prepare the fixed Russian and English Wikipedia samples used in experiments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from neuron_ripper.storage import PROJECT_ROOT


def articles(config, start, stop=None):
    offset = start
    while stop is None or offset < stop:
        length = 100 if stop is None else min(100, stop - offset)
        query = urlencode({
            "dataset": "wikimedia/wikipedia", "config": config,
            "split": "train", "offset": offset, "length": length,
        })
        request = Request(f"https://datasets-server.huggingface.co/rows?{query}",
                          headers={"User-Agent": "neuron-ripper/1.0"})
        with urlopen(request, timeout=60) as response:
            rows = json.load(response).get("rows", [])
        if not rows:
            break
        offset += len(rows)
        for item in rows:
            yield (item.get("row", {}).get("text") or "").strip()


def sample(config, split):
    if split == "calibration":
        return [text for text in articles(config, 0, 200) if len(text) >= 400]

    texts = []
    characters = 0
    for text in articles(config, 500):
        if len(text) >= 200:
            texts.append(text)
            characters += len(text)
            if characters >= 250_000:
                break
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("evaluation", "calibration"))
    split = parser.parse_args().split
    name = "wiki_eval.json" if split == "evaluation" else "wiki_cal.json"
    output = PROJECT_ROOT / "data" / name
    data = {lang: sample(f"20231101.{lang}", split) for lang in ("ru", "en")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        path.replace(output)
    print(f"Saved {output}")


# python -m neuron_ripper.datasets.wikipedia evaluation
if __name__ == "__main__":
    main()
