"""Pure helpers for building the catalog and simulated sessions; Spark-free so they are unit-tested locally."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .sources import fetch_esci, read_category_snapshot

SNAPSHOTS = Path(__file__).resolve().parents[2] / "snapshots"
START = date(2025, 1, 1)
DAYS = 180
CUTOFF = START + timedelta(days=DAYS - 14)
SEED = 42


# Standard ESCI gains (Exact, Substitute, Complement, Irrelevant) used for NDCG.
ESCI_GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
# How much a query's category counts toward a product's category; C/I queries say little about the product.
VOTE_WEIGHT = {"E": 5, "S": 2}


def _rng(*parts) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def synthetic_price(product_id: str, median: float, sigma: float, seed: int) -> float:
    """ESCI has no prices: draw a lognormal around the category median, fixed per product."""
    price = median * _rng(seed, product_id).lognormvariate(0.0, sigma)
    return round(max(price, 1.0), 2)


def category_vote(votes: list[tuple[str, str]]) -> str | None:
    """Category of a product from (query category, esci_label) pairs; None if no E/S votes."""
    scores = defaultdict(int)
    for category, label in votes:
        scores[category] += VOTE_WEIGHT.get(label, 0.0)
    scores = {c: s for c, s in scores.items() if s > 0}
    if not scores:
        return None
    return min(scores, key=lambda c: (-scores[c], c))


MEDIANS = {
    "Electronics": 80,
    "Computers & Accessories": 60,
    "Cell Phones & Accessories": 25,
    "Camera & Photo": 150,
    "Home & Kitchen": 35,
    "Tools & Home Improvement": 40,
    "Clothing, Shoes & Jewelry": 30,
    "Beauty & Personal Care": 15,
    "Health & Household": 18,
    "Sports & Outdoors": 35,
    "Toys & Games": 25,
    "Baby": 25,
    "Pet Supplies": 20,
    "Grocery & Gourmet Food": 12,
    "Automotive": 30,
    "Office Products": 15,
    "Arts, Crafts & Sewing": 15,
    "Books & Media": 15,
    "Video Games": 40,
    "Patio, Lawn & Garden": 45,
}


def select_queries(examples, categories):
    """Reproduce RTS's 10K US queries. The selection seed is fixed with the snapshots."""
    ids = examples["query_id"].unique().to_pylist()
    subset = sorted(ids, key=lambda q: hashlib.sha256(f"42|{q}".encode()).digest())[:10000]
    if set(map(str, subset)) != set(categories):
        raise ValueError("query snapshot does not match the selected ESCI queries")
    selected = examples.filter(pc.is_in(examples["query_id"], value_set=pa.array(subset)))
    selected = selected.sort_by([("query_id", "ascending"), ("product_id", "ascending")])
    queries = selected.select(["query_id", "query", "split"]).group_by(["query_id", "query", "split"]).aggregate([])
    queries = queries.sort_by("query_id")
    if len(queries) != len(subset):
        raise ValueError("conflicting query text or split for a query ID")
    queries = queries.append_column("category", pa.array([categories[str(i)] for i in sorted(subset)]))
    labels = selected.select(["query_id", "product_id", "esci_label", "split"])
    return queries, labels.append_column("gain", pa.array([ESCI_GAIN[x] for x in labels["esci_label"].to_pylist()]))


def snapshot(name, key):
    rows = read_category_snapshot(SNAPSHOTS / name, key, set(MEDIANS))
    if len(dict(rows)) != len(rows):
        raise ValueError(f"duplicate keys in {name}")
    return dict(rows)


def build_catalog(directory):
    examples = pq.read_table(
        fetch_esci(directory, "shopping_queries_dataset_examples.parquet"),
        columns=["query_id", "query", "split", "product_id", "esci_label"],
        filters=[("product_locale", "=", "us"), ("large_version", "=", 1)],
    )
    categories = snapshot("query_categories.csv.gz", "query_id")
    queries, labels = select_queries(examples, categories)
    votes = defaultdict(list)
    for q, pid, label in zip(*labels.select(["query_id", "product_id", "esci_label"]).to_pydict().values()):
        votes[pid].append((categories[str(q)], label))
    columns = [
        "product_id",
        "product_title",
        "product_description",
        "product_bullet_point",
        "product_brand",
        "product_color",
    ]
    products = pq.read_table(
        fetch_esci(directory, "shopping_queries_dataset_products.parquet"),
        columns=columns,
        filters=[("product_locale", "=", "us"), ("product_id", "in", list(votes))],
    )
    products = products.sort_by("product_id").rename_columns(
        ["product_id", "title", "description", "bullet_points", "brand", "color"]
    )
    ids = products["product_id"].to_pylist()
    if len(ids) != len(set(ids)) or set(ids) != set(votes):
        raise ValueError("missing or duplicate US products")
    titles = snapshot("product_title_categories.csv.gz", "product_id")
    voted = {p: category_vote([(c, l) for c, l in votes[p] if c]) for p in ids}
    if set(titles) != {p for p in ids if not voted[p]}:
        raise ValueError("title snapshot does not match products without a category vote")
    cats = [voted[p] or titles[p] for p in ids]
    prices = [synthetic_price(p, MEDIANS[c], 0.6, SEED) if c else None for p, c in zip(ids, cats)]
    products = products.append_column("category", pa.array(cats)).append_column("price", pa.array(prices))
    products = products.append_column("category_source", pa.array(["query_vote" if voted[p] else "title" for p in ids]))
    return {
        "queries": queries,
        "esci_labels": labels,
        "products": products.append_column("launch_date", pa.array([launch_date(p) for p in ids])),
    }


def launch_date(pid):
    rng = _rng(SEED, "launch", pid)
    return START + timedelta(days=rng.randrange(1, DAYS) if rng.random() < 0.3 else 0)
