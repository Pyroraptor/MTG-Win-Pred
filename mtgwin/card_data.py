"""Fetch card attributes from Scryfall for the cards that appear in a prepared Parquet.

    python -m mtgwin.card_data --parquet data/game.parquet --out data/card_attributes.csv

Sends about one request per 75 cards to Scryfall's collection endpoint (a few requests for a
set), with a delay between requests, a descriptive User-Agent, and an Accept header. Results
are saved locally, so run it once and reuse the file. Scryfall's rules ask you to cache data
rather than re-request it, to credit them, and not to republish their data, so keep the output
file out of any public repository (``data/`` is git-ignored here).

Only structural fields are kept (mana value, colors, type line, rarity, power/toughness,
keywords). Rules text is deliberately not stored.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd
import pyarrow.parquet as pq

from .config import DECK_PREFIX

API_URL = "https://api.scryfall.com/cards/collection"
HEADERS = {
    "User-Agent": "mtg-winpred/0.1 (personal research project)",
    "Accept": "application/json;q=0.9,*/*;q=0.8",
    "Content-Type": "application/json",
}
BATCH = 75  # the endpoint's maximum number of identifiers per request
FIELDS = [
    "card",
    "scryfall_name",
    "mana_value",
    "type_line",
    "colors",
    "color_identity",
    "rarity",
    "power",
    "toughness",
    "keywords",
    "layout",
]


def normalize_name(name: str) -> str:
    """Case-, whitespace- and quote-insensitive key for matching card names."""
    s = unicodedata.normalize("NFKC", name).replace("\u2026", "...")
    s = re.sub(r"\s*\.\s\.\s\.", "...", s)  # 17Lands writes "Title . . ." where Scryfall has "Title..."
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"')):
        s = s.replace(a, b)
    return " ".join(s.lower().split())


def query_name(name: str) -> str:
    """Name as Scryfall spells it, for names where 17Lands differs (ellipsis titles)."""
    return re.sub(r"\s*\.\s\.\s\.", "...", name.replace("\u2026", "..."))


def front_face(name: str) -> str:
    return name.split(" // ")[0]


def parse_card(card: dict) -> dict:
    """Pick the structural fields from a Scryfall card object (front face for fields that live on faces)."""
    faces = card.get("card_faces") or []
    face = faces[0] if faces else {}
    colors = card.get("colors")
    if colors is None:
        colors = face.get("colors", [])
    return {
        "scryfall_name": card["name"],
        "mana_value": float(card.get("cmc", 0.0)),
        "type_line": card.get("type_line") or face.get("type_line", ""),
        "colors": "".join(colors or []),
        "color_identity": "".join(card.get("color_identity", [])),
        "rarity": card.get("rarity", ""),
        "power": card.get("power", face.get("power", "")) or "",
        "toughness": card.get("toughness", face.get("toughness", "")) or "",
        "keywords": ";".join(card.get("keywords", [])),
        "layout": card.get("layout", ""),
    }


def _post(identifiers: list[dict], retries: int = 4) -> dict:
    body = json.dumps({"identifiers": identifiers}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(API_URL, data=body, headers=HEADERS, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:  # rate limited: back off and retry
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def fetch_attributes(
    names: list[str], post: Callable[[list[dict]], dict] = _post, delay: float = 0.12
) -> tuple[pd.DataFrame, list[str]]:
    """Look up each name; returns (attributes table, names that could not be matched)."""
    found: dict[str, dict] = {}

    def run(pairs: list[tuple[str, str]]) -> None:
        for i in range(0, len(pairs), BATCH):
            chunk = pairs[i : i + BATCH]
            resp = post([{"name": query} for _, query in chunk])
            time.sleep(delay)
            by_key: dict[str, dict] = {}
            for card in resp.get("data", []):
                by_key[normalize_name(card["name"])] = card
                by_key.setdefault(normalize_name(front_face(card["name"])), card)
            for requested, query in chunk:
                card = by_key.get(normalize_name(query)) or by_key.get(normalize_name(front_face(query)))
                if card is not None:
                    found[requested] = parse_card(card)

    run([(n, n) for n in names])
    retry = [(n, query_name(front_face(n))) for n in names if n not in found and (" // " in n or query_name(n) != n)]
    if retry:
        run(retry)
    rows = [{"card": n, **found[n]} for n in names if n in found]
    unmatched = [n for n in names if n not in found]
    return pd.DataFrame(rows, columns=FIELDS), unmatched


def card_names_from_parquet(path: str) -> list[str]:
    cols = pq.ParquetFile(path).schema_arrow.names
    return [c[len(DECK_PREFIX):] for c in cols if c.startswith(DECK_PREFIX)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="Prepared Parquet whose deck_* columns name the cards")
    ap.add_argument("--out", default="data/card_attributes.csv")
    ap.add_argument("--delay", type=float, default=0.12, help="seconds between requests (Scryfall asks for 50-100 ms or more)")
    args = ap.parse_args()

    names = card_names_from_parquet(args.parquet)
    print(f"Looking up {len(names)} cards in {-(-len(names) // BATCH)} request(s)...")
    df, unmatched = fetch_attributes(names, delay=args.delay)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Matched {len(df)} of {len(names)}; wrote {out}")
    if unmatched:
        (out.with_suffix(".unmatched.txt")).write_text("\n".join(unmatched) + "\n")
        print(f"{len(unmatched)} unmatched (listed in {out.with_suffix('.unmatched.txt')}):")
        for n in unmatched[:20]:
            print("  ", n)


if __name__ == "__main__":
    main()
