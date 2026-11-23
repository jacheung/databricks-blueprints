"""Builds docs/map_vs_iterable.svg: the plain map-style TimeSeriesDataSet path vs the iterable-of-shards path,
with the one-time Spark preprocessing the iterable path adds and where to swap.

Uses the diagramsmith skill. Run from ai-runtime-sharded-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_map_vs_iterable.py [--theme databricks] [--png]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

DELTA, AIR = "primary-icon-orange-delta-table.svg", "ai-runtime-icon-full-color.svg"

opt = args(Path(__file__).parent / "map_vs_iterable.svg")
TOP, BOTTOM = 96, 520
d = Diagram(1400, 540, opt.theme, flows={
    "mem": "map-style: whole table in RAM",
    "chunk": "iterable of map-style shards",
})
# panel x, width; buses run in the 30 px gaps between panels
P1, P2, P3, P4, P5 = (20, 200), (250, 280), (560, 260), (850, 290), (1170, 210)
BUS1, BUS2, BUS3, BUS4 = 235, 545, 835, 1155
ROW_MEM, ROW_CHUNK = 205, 395  # lane centers


def col(p):
    return p[0] + 15, p[1] - 30


d.header("Map-style until it doesn't fit, then an iterable of map-style shards",
         "The iterable path adds one prep step: shard whole series with Spark, then fit global encoders and "
         "scalers in one pass, so every shard yields the same tensors.")
d.legend()

# --- 1. Source -----------------------------------------------------------------------------------------------------
d.panel(P1[0], TOP, P1[1], BOTTOM - TOP, "1 · SOURCE", "Unity Catalog", tint="warm")
x, w = col(P1)
h = node_height(2)
table = d.node(DELTA, "stallion_sales", x, centered((ROW_MEM + ROW_CHUNK) / 2, h), w,
               "row per series × month", "Delta table")

# --- 2. Prepare (the step the iterable path adds) ------------------------------------------------------------------
d.panel(P2[0], TOP, P2[1], BOTTOM - TOP, "2 · PREPARE", "once, before training")
x, w = col(P2)
h = node_height(1)
mem_prep = d.node(None, "No preprocessing", x, centered(ROW_MEM, h), w, "read the table as-is", dashed=True)
h = node_height(4)
prep = d.node(None, "Shard by series + fit pass", x, centered(ROW_CHUNK, h), w,
              "shard = hash(agency, sku) % N", "CLUSTER BY (shard)",
              "fit pass: encoders, pooled scalers,", "per-series normalizer", accent=True)
d.arrow(f"M{table[4]} {table[2] - 8} H{BUS1} V{mem_prep[2]} H{x - HEAD}", "mem")
d.arrow(f"M{table[4]} {table[2] + 8} H{BUS1 + 6} V{prep[2]} H{x - HEAD}", "chunk")

# --- 3. Load -------------------------------------------------------------------------------------------------------
d.panel(P3[0], TOP, P3[1], BOTTOM - TOP, "3 · LOAD (SPARK CONNECT)", "into the A10 node's RAM")
x, w = col(P3)
h = node_height(2)
mem_load = d.node(None, "toPandas(), whole table", x, centered(ROW_MEM, h), w,
                  "one pandas frame", "~0.9 GiB per M rows")
chunk_load = d.node(None, "filter(shard == k)", x, centered(ROW_CHUNK, h), w,
                    ".toPandas(), one shard", "next shard prefetched")
d.arrow(f"M{mem_prep[4]} {mem_prep[2]} H{x - HEAD}", "mem")
d.arrow(f"M{prep[4]} {prep[2]} H{x - HEAD}", "chunk")

# the swap point, between the lanes
mid = (mem_load[1] + chunk_load[0]) / 2
d.label(x + w / 2, mid - 6, "swap at ~50M rows on an A10")
d.sub(x + w / 2, mid + 12, "51 GiB container limit")

# --- 4. Dataset ----------------------------------------------------------------------------------------------------
d.panel(P4[0], TOP, P4[1], BOTTOM - TOP, "4 · DATASET", "what the DataLoader iterates")
x, w = col(P4)
h = node_height(2)
mem_ds = d.node(None, "TimeSeriesDataSet (map)", x, centered(ROW_MEM, h), w,
                "index every window, slice RAM", "global shuffle")
h = node_height(3)
chunk_ds = d.node(None, "ChunkedSeriesDataset", x, centered(ROW_CHUNK, h), w,
                  "IterableDataset over shards; each is a", "map-style from_parameters(fitted, k)",
                  "shuffle within shard, random order", accent=True)
d.arrow(f"M{mem_load[4]} {mem_load[2]} H{x - HEAD}", "mem")
d.arrow(f"M{chunk_load[4]} {chunk_load[2]} H{x - HEAD}", "chunk")
# loop: when a shard is exhausted, load the next one
loop_y = chunk_ds[1] + 28
d.arrow(f"M{x + w / 2} {chunk_ds[1]} V{loop_y} H{P3[0] + P3[1] / 2} V{chunk_load[1] + HEAD}", "chunk")
d.label((P3[0] + P3[1] / 2 + x + w / 2) / 2, loop_y - 8, "next shard")

# --- 5. Train ------------------------------------------------------------------------------------------------------
d.panel(P5[0], TOP, P5[1], BOTTOM - TOP, "5 · TRAIN", "AI Runtime, 1× A10")
x, w = col(P5)
h = node_height(3)
fit = d.node(AIR, "Trainer.fit", x, centered((ROW_MEM + ROW_CHUNK) / 2, h), w,
             "one TFT, one fit", "same tensor layout", "from either path")
d.arrow(f"M{mem_ds[4]} {mem_ds[2]} H{BUS4} V{fit[2] - 8} H{x - HEAD}", "mem")
d.arrow(f"M{chunk_ds[4]} {chunk_ds[2]} H{BUS4 + 6} V{fit[2] + 8} H{x - HEAD}", "chunk")

d.save(opt.out, png=opt.png)
