"""Stage canonical rows for Spark and record reproducible build inputs."""

import hashlib
import json
import platform
from operator import itemgetter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import CUTOFF, DAYS, SEED, SNAPSHOTS, START
from .sources import ESCI_COMMIT, ESCI_FILES, sha256_file

KEYS = {
    "products": ["product_id"],
    "queries": ["query_id"],
    "esci_labels": ["query_id", "product_id"],
    "users": ["user_id"],
    "session_events": ["event_id"],
    "orders": ["order_id"],
    "sim_sessions": ["session_id"],
}


def stage_tables(directory, catalog, simulation):
    """Hash logical rows, independent of Parquet encoding, input ordering and Arrow chunk boundaries."""
    stats = {}
    for name, keys in KEYS.items():
        if name in catalog:
            table = catalog[name].sort_by([(key, "ascending") for key in keys])
            rows = (row for batch in table.to_batches(max_chunksize=8192) for row in batch.to_pylist())
        else:
            # Hash the native UTC datetimes directly. Converting a million timestamps back from Arrow is slow.
            rows = sorted(simulation[name], key=itemgetter(*keys))
            table = pa.Table.from_pylist(rows)
        digest = hashlib.sha256()
        for row in rows:
            record = json.dumps(row, default=str, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            digest.update((record + "\n").encode("utf-8"))
        pq.write_table(table, directory / f"{name}.parquet")
        stats[name] = {"rows": len(table), "sha256": digest.hexdigest()}
    return stats


def manifest(stats):
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "lib/data").glob("*.py"))
    return {
        "code_sha256": {str(p.relative_to(root)): sha256_file(p) for p in files},
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "esci_commit": ESCI_COMMIT,
        "inputs": ESCI_FILES,
        "snapshots": {p.name: sha256_file(p) for p in sorted(SNAPSHOTS.glob("*.csv.gz"))},
        "seed": SEED,
        "start": START.isoformat(),
        "days": DAYS,
        "cutoff": CUTOFF.isoformat(),
        "users": stats["users"]["rows"],
        "sessions": stats["sim_sessions"]["rows"],
        "tables": stats,
    }
