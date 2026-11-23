# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Loading crossover: where does the in-memory path stop fitting on an A10?
# MAGIC
# MAGIC Run on **AI Runtime, 1× A10**. This measures **loading only**, with no training. Run it once per (table, mode),
# MAGIC each in its own job run, because an out-of-memory kill takes the whole Python process down.
# MAGIC
# MAGIC * `in_memory`: `toPandas()` → `prepare` → one TimeSeriesDataSet → 50 batches.
# MAGIC * `chunked`: fit pass over every shard → stream `stream_shards` shards of batches.
# MAGIC
# MAGIC After every stage, the notebook appends process RSS and container (cgroup) memory to
# MAGIC `loading_crossover_log`. When a run dies, its last row shows how far it got and how much memory it held.

# COMMAND ----------

import subprocess
import sys

import torch

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
    f"torch=={torch.__version__.split('+')[0]}", "pytorch-forecasting==1.4.0", "psutil",
])
dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "serverless_stable_jon_cheung_catalog", "Catalog")
dbutils.widgets.text("schema", "tft_express_ucdataset", "Schema")
dbutils.widgets.text("table", "stallion_sales", "Table")
dbutils.widgets.dropdown("load_mode", "in_memory", ["in_memory", "chunked"], "Load mode")
dbutils.widgets.text("stream_shards", "4", "Shards to stream (chunked)")

catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
table = f"{catalog}.{schema}.{dbutils.widgets.get('table')}"
load_mode = dbutils.widgets.get("load_mode")
stream_shards = int(dbutils.widgets.get("stream_shards"))
log_table = f"{catalog}.{schema}.loading_crossover_log"

import datetime
import resource
import time
import uuid

import psutil
from pyspark.sql import functions as F
from pytorch_forecasting import TimeSeriesDataSet

import loaders
import tft_config as cfg

run_tag = uuid.uuid4().hex[:8]
rows = spark.table(table).count()
t_start = time.perf_counter()
_pending = []


def _cgroup_gb(name):
    try:
        return int(open(f"/sys/fs/cgroup/memory/{name}").read()) / 1024**3
    except OSError:
        return None


def log(stage, note="", flush=True):
    """Record memory after a stage. Flush immediately where the process might be killed next."""
    row = dict(
        run_tag=run_tag, table=table.split(".")[-1], rows=rows, mode=load_mode, stage=stage, note=note,
        rss_gb=psutil.Process().memory_info().rss / 1024**3,
        peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        cgroup_gb=_cgroup_gb("memory.usage_in_bytes"), cgroup_limit_gb=_cgroup_gb("memory.limit_in_bytes"),
        elapsed_s=time.perf_counter() - t_start, ts=datetime.datetime.now(datetime.timezone.utc),
    )
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
    _pending.append(row)
    if flush or len(_pending) >= 10:
        flush_log()


def flush_log():
    if _pending:
        spark.createDataFrame(list(_pending)).write.mode("append").saveAsTable(log_table)
        _pending.clear()


log("start", f"{rows:,} rows")
cutoff = spark.table(table).agg(F.max("time_idx")).first()[0] - cfg.MAX_PREDICTION_LENGTH

# COMMAND ----------

if load_mode == "in_memory":
    pdf = spark.table(table).select(*cfg.COLUMNS).toPandas()
    log("to_pandas")
    pdf = loaders.prepare(pdf)
    log("prepare", f"frame {pdf.memory_usage(deep=False).sum() / 1024**3:.2f} GB")
    training = TimeSeriesDataSet(pdf[pdf.time_idx <= cutoff], **cfg.dataset_kwargs())
    log("dataset_built", f"{len(training):,} samples")
    for i, _ in enumerate(training.to_dataloader(train=True, batch_size=128, num_workers=0)):
        if i == 49:
            break
    log("batches", "50 batches")
else:
    reader = loaders.spark_reader(spark, table)
    read = reader.read_shard
    stage = {"name": "fit_pass"}

    def read_and_log(shard, max_time_idx=None):
        chunk = read(shard, max_time_idx)
        log(stage["name"], f"shard {shard}: {len(chunk):,} rows", flush=False)  # written every 10 shards
        return chunk

    reader.read_shard = read_and_log
    log("reader", f"{len(reader.shards)} shards")
    params = loaders.fit_parameters(reader, cutoff)
    log("fit_pass_done")
    stage["name"] = "stream"
    subset = loaders.Reader(read_shard=read_and_log, distinct=reader.distinct, shards=reader.shards[:stream_shards])
    n = sum(1 for _ in loaders.ChunkedSeriesDataset(subset, params, max_time_idx=cutoff, batch_size=128, seed=0))
    log("streamed", f"{stream_shards} shards, {n:,} batches")

log("done")
