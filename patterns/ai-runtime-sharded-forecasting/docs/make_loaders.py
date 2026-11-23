"""Builds docs/loaders.svg: UC table → in-memory or chunked loading → one TimeSeriesDataSet path → one fit → express serving.

Uses the diagramsmith skill. Run from ai-runtime-sharded-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_loaders.py [--theme databricks] [--png]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

DELTA, AIR, MLFLOW, SERVE = ("primary-icon-orange-delta-table.svg", "ai-runtime-icon-full-color.svg",
                             "mlflow-logo-black-rgb.svg", "primary-icon-orange-productionize.svg")

opt = args(Path(__file__).parent / "loaders.svg")
TOP, BOTTOM = 96, 470
d = Diagram(1400, 490, opt.theme, flows={
    "mem": "in-memory: up to ~50M rows on an A10",
    "chunk": "chunked: beyond that, memory stays flat",
    "shared": "shared: train → register → serve",
})
# panel x, width; buses run in the 30 px gaps between panels
P1, P2, P3, P4, P5 = (20, 220), (270, 270), (570, 290), (890, 220), (1140, 240)
BUS1, BUS2, BUS3, BUS4 = 255, 555, 875, 1125
ROW_MEM, ROW_CHUNK = 205, 400  # lane centers


def col(p):
    return p[0] + 15, p[1] - 30


d.header("TimeSeriesDataSet is in-memory only, so big tables stream in shards",
         "Both paths build identical tensors from the same fitted parameters, then share one fit, "
         "one express registration and one endpoint.")
d.legend()

# --- 1. Unity Catalog ----------------------------------------------------------------------------------------------
d.panel(P1[0], TOP, P1[1], BOTTOM - TOP, "1 · UNITY CATALOG", "generated on serverless", tint="warm")
x, w = col(P1)
h = node_height(3)
table = d.node(DELTA, "stallion_sales", x, centered((ROW_MEM + ROW_CHUNK) / 2, h), w,
               "one row per series × month", "shard = hash(series) % N", "CLUSTER BY (shard)")

# --- 2. Load -------------------------------------------------------------------------------------------------------
d.panel(P2[0], TOP, P2[1], BOTTOM - TOP, "2 · LOAD (SPARK CONNECT)", "on AI Runtime, UC permissions apply")
x, w = col(P2)
h = node_height(2)
mem_load = d.node(None, "spark.table().toPandas()", x, centered(ROW_MEM, h), w,
                  "whole table → one pandas frame", "must fit in the node's RAM")
h = node_height(3)
chunk_load = d.node(None, "Stream shards of series", x, centered(ROW_CHUNK, h), w,
                    "fit pass: pool encoders + scalers", "then filter(shard == k).toPandas()",
                    "random shard order, next prefetched")
d.arrow(f"M{table[4]} {table[2] - 8} H{BUS1} V{mem_load[2]} H{x - HEAD}", "mem")
d.arrow(f"M{table[4]} {table[2] + 8} H{BUS1 + 6} V{chunk_load[2]} H{x - HEAD}", "chunk")

# --- 3. TimeSeriesDataSet ------------------------------------------------------------------------------------------
d.panel(P3[0], TOP, P3[1], BOTTOM - TOP, "3 · TIMESERIESDATASET", "map-style: windows index into RAM")
x, w = col(P3)
h = node_height(2)
mem_ds = d.node(None, "One TimeSeriesDataSet", x, centered(ROW_MEM, h), w,
                "self.data = every row as tensors", "(series, start) → slice in RAM", accent=True)
h = node_height(2)
chunk_ds = d.node(None, "A TimeSeriesDataSet per shard", x, centered(ROW_CHUNK, h), w,
                  "iterable of map-style shards", "same tensors as the full frame")
d.arrow(f"M{mem_load[4]} {mem_load[2]} H{x - HEAD}", "mem")
d.arrow(f"M{chunk_load[4]} {chunk_load[2]} H{x - HEAD}", "chunk")
mid = (mem_ds[1] + chunk_ds[0]) / 2
d.label(x + w / 2, mid - 4, "in-memory: ~0.9 GiB per M rows, OOM at 60M")
d.label(x + w / 2, mid + 14, "chunked: ~1.7 GiB from 6M to 60M rows")

# --- 4. Train ------------------------------------------------------------------------------------------------------
d.panel(P4[0], TOP, P4[1], BOTTOM - TOP, "4 · TRAIN", "AI Runtime, 1× A10")
x, w = col(P4)
h = node_height(3)
fit = d.node(AIR, "Trainer.fit", x, centered((ROW_MEM + ROW_CHUNK) / 2, h), w,
             "TemporalFusionTransformer", "one model, one fit", "fed by either loader", accent=True)
d.arrow(f"M{mem_ds[4]} {mem_ds[2]} H{BUS3} V{fit[2] - 8} H{x - HEAD}", "mem")
d.arrow(f"M{chunk_ds[4]} {chunk_ds[2]} H{BUS3 + 6} V{fit[2] + 8} H{x - HEAD}", "chunk")

# --- 5. Express deployment -----------------------------------------------------------------------------------------
d.panel(P5[0], TOP, P5[1], BOTTOM - TOP, "5 · EXPRESS DEPLOY", "no container image build", tint="cool")
x, w = col(P5)
h = node_height(2)
reg = d.node(MLFLOW, "pyfunc → UC", x, centered(ROW_MEM, h), w,
             "register_model(env_pack=", "\"databricks_model_serving\")")
endpoint = d.node(SERVE, "Model Serving", x, centered(ROW_CHUNK, h), w,
                  "GPU_SMALL (A10)", "same env as training")
d.arrow(f"M{fit[4]} {fit[2]} H{BUS4} V{reg[2]} H{x - HEAD}", "shared")
d.varrow(x + w / 2, reg[1], endpoint[0], "shared")

d.save(opt.out, png=opt.png)
