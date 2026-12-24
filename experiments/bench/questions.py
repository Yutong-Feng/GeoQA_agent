"""Questions of the benchmark subsets and their development and test splits.

Every subset stores one JSON file per question under a difficulty folder. The benchmark
reuses file names across difficulty folders for different questions, so a question's id
is its folder and file stem, such as `Single/OWID-01-CONTEMPORARY-03`.
"""

import json
import random
from pathlib import Path

# Folder of each subset under its download root, with the short name records carry.
SUBSETS = {"World Bank Open Data": "wb", "Our World in Data": "owid", "Singapore GeoData": "sg"}


def questions(root: Path, subsets: list[str]) -> list[dict]:
    """Every question of the named subsets, with `id` and `subset` added, in id order.

    Raises:
        ValueError: Two questions share an id.
    """
    out = []
    for subset in subsets:
        for path in sorted((root / subset).glob("*/*.json")):
            if path.parent.name == "source_data":
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            out.append({"id": f"{subset}/{path.parent.name}/{path.stem}", "subset": SUBSETS[subset], **record})
    ids = [q["id"] for q in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids {sorted({i for i in ids if ids.count(i) > 1})}")
    return sorted(out, key=lambda q: q["id"])


def stratum(q: dict) -> tuple[str, str, str]:
    """The group a question is split within: its data source, difficulty and purpose label.

    The data source is the Singapore category (government data, OSM or both) and the subset
    for the national questions, whose subset names their single provider.
    """
    return q.get("category", q["subset"]), q["difficulty"], q["label"]


def split(items: list[dict], seed: int, test_share: float) -> dict[str, list[str]]:
    """Question ids of the development and test splits, drawn within each stratum with a fixed seed."""
    rng = random.Random(seed)
    out: dict[str, list[str]] = {"dev": [], "test": []}
    for group in sorted({stratum(q) for q in items}):
        ids = sorted(q["id"] for q in items if stratum(q) == group)
        rng.shuffle(ids)
        n_test = round(len(ids) * test_share)
        out["test"] += ids[:n_test]
        out["dev"] += ids[n_test:]
    return {k: sorted(v) for k, v in out.items()}
