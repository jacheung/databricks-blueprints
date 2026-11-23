# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Train the TFT on AI Runtime, log it, register it for express deployment
# MAGIC
# MAGIC Run this on **AI Runtime (serverless GPU), 1× A10**. It follows the stallion tutorial: TimeSeriesDataSet, then
# MAGIC `TemporalFusionTransformer.from_dataset`, then `lightning.Trainer`. Only the loading step changes:
# MAGIC
# MAGIC | `load_mode` | How the UC table gets into TimeSeriesDataSet | Use when |
# MAGIC |---|---|---|
# MAGIC | `in_memory` | `spark.table(...).toPandas()`, then one TimeSeriesDataSet | the table fits in the GPU node's memory |
# MAGIC | `chunked` | one pass to fit encoders and scalers, then stream one shard of whole series at a time: `filter(shard == k).toPandas()` → TimeSeriesDataSet → batches | it doesn't |
# MAGIC
# MAGIC Both modes produce the same dataset parameters, the same model and the same pyfunc. The model is registered
# MAGIC with `env_pack="databricks_model_serving"`, so serving reuses this notebook's environment instead of building a
# MAGIC container. It has to be registered from AI Runtime so that it can be served on GPU.

# COMMAND ----------

# Install the tutorial's stack, pinning torch to the AI environment's build so pip keeps its CUDA wheel.
# The pin drops the local tag ("+cu126"): the index has no such wheel, but the installed build satisfies "==2.7.1".
import subprocess
import sys

import torch

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
    f"torch=={torch.__version__.split('+')[0]}",
    "pytorch-forecasting==1.4.0", "pytorch_optimizer", "mlflow>=3.12", "databricks-sdk>=0.102.0",
])
dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "serverless_stable_jon_cheung_catalog", "Catalog")
dbutils.widgets.text("schema", "tft_express_ucdataset", "Schema")
dbutils.widgets.text("table", "stallion_sales", "Table")
dbutils.widgets.dropdown("load_mode", "in_memory", ["in_memory", "chunked"], "Load mode")
dbutils.widgets.text("max_epochs", "50", "Max epochs")
dbutils.widgets.text("batch_size", "128", "Batch size")
dbutils.widgets.text("model_name", "tft_stallion", "UC model name")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
load_mode = dbutils.widgets.get("load_mode")
max_epochs = int(dbutils.widgets.get("max_epochs"))
batch_size = int(dbutils.widgets.get("batch_size"))
table = f"{catalog}.{schema}.{dbutils.widgets.get('table')}"
model_name = f"{catalog}.{schema}.{dbutils.widgets.get('model_name')}"

import os

# Express packaging captures this environment. Registering from a CPU notebook would package CPU wheels.
if not os.environ.get("DATABRICKS_ACCELERATOR"):
    raise RuntimeError("Run this notebook on AI Runtime (serverless GPU): the model is served on GPU.")
print("accelerator:", os.environ["DATABRICKS_ACCELERATOR"], "| load_mode:", load_mode)

# COMMAND ----------

import resource
import time

import lightning.pytorch as pl
import mlflow
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from pyspark.sql import functions as F
from pytorch_forecasting import Baseline, TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import MAE

import loaders
import tft_config as cfg


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far (Linux reports ru_maxrss in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


rss_start = peak_rss_gb()
max_time_idx = spark.table(table).agg(F.max("time_idx")).first()[0]
cutoff = max_time_idx - cfg.MAX_PREDICTION_LENGTH  # the tutorial's split: hold out the last 6 months

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load: the only step that differs between modes

# COMMAND ----------

t0 = time.perf_counter()
if load_mode == "in_memory":
    pdf = loaders.prepare(spark.table(table).select(*cfg.COLUMNS).toPandas())
    training, validation = loaders.load_in_memory(pdf, cutoff)
    params = training.get_parameters()
    template = training
    train_dl = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=batch_size * 10, num_workers=0)
    num_train_samples = len(training)
else:
    reader = loaders.spark_reader(spark, table)
    params = loaders.fit_parameters(reader, cutoff)  # one streaming pass; matches a full-frame fit
    template = TimeSeriesDataSet.from_parameters(params, reader.read_shard(reader.shards[0], cutoff))
    train_dl = loaders.ChunkedSeriesDataset(reader, params, max_time_idx=cutoff, batch_size=batch_size, seed=0).to_dataloader()
    val_dl = loaders.ChunkedSeriesDataset(reader, params, predict=True, batch_size=batch_size * 10).to_dataloader()
    num_train_samples = None  # unknown until the first pass
load_seconds = time.perf_counter() - t0
rss_after_load = peak_rss_gb()
print(f"load: {load_seconds:.1f}s, peak RSS {rss_after_load:.2f} GB (started at {rss_start:.2f} GB)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Baseline, model, training

# COMMAND ----------


class Throughput(pl.Callback):
    """Counts the training samples seen, so the two loaders can be compared on samples/s."""

    def __init__(self):
        self.samples, self.seconds, self._t = 0, 0.0, None

    def on_train_epoch_start(self, trainer, module):
        self._t = time.perf_counter()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.samples += batch[0]["encoder_lengths"].shape[0]

    def on_train_epoch_end(self, trainer, module):
        self.seconds += time.perf_counter() - self._t


def predict_val(m):
    """(output, target) on the validation windows. predict() needs a TimeSeriesDataSet loader, so chunked mode goes shard by shard."""
    kw = dict(trainer_kwargs=dict(accelerator="gpu", logger=False))
    if load_mode == "in_memory":
        pred = m.predict(val_dl, return_y=True, **kw)
        return pred.output, pred.y
    return loaders.predict_chunked(m, reader, params, batch_size=batch_size * 10, **kw)


experiment = f"/Users/{spark.sql('select current_user()').first()[0]}/ai-runtime-sharded-forecasting-runs"
mlflow.set_experiment(experiment)

with mlflow.start_run(run_name=f"tft-{load_mode}") as run:
    baseline_mae = MAE()(*predict_val(Baseline())).item()

    pl.seed_everything(42)
    model = TemporalFusionTransformer.from_dataset(template, **cfg.tft_kwargs())
    print(f"parameters: {model.size() / 1e3:.1f}k")

    checkpoint = ModelCheckpoint(monitor="val_loss", mode="min")
    throughput = Throughput()
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[
            EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=10, mode="min"),
            LearningRateMonitor(),
            checkpoint,
            throughput,
        ],
        # per-epoch losses and learning rate go to this same MLflow run
        logger=MLFlowLogger(experiment_name=experiment, tracking_uri="databricks", run_id=run.info.run_id),
        enable_progress_bar=False,
        default_root_dir="/tmp/tft",
    )
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    best = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path, weights_only=False)
    val_mae = MAE()(*predict_val(best)).item()

    metrics = {
        "baseline_val_mae": baseline_mae,
        "val_mae": val_mae,
        "load_seconds": load_seconds,
        "peak_rss_gb_after_load": rss_after_load,
        "peak_rss_gb": peak_rss_gb(),
        "train_samples_per_second": throughput.samples / max(throughput.seconds, 1e-9),
        "epochs": trainer.current_epoch,
        "best_val_loss": checkpoint.best_model_score.item(),
    }
    mlflow.log_params({"load_mode": load_mode, "table": table, "batch_size": batch_size, "max_epochs": max_epochs,
                       "num_series": int(spark.table(table).select("agency", "sku").distinct().count()),
                       **{k: v for k, v in cfg.tft_kwargs().items() if k != "loss"}})
    mlflow.log_metrics(metrics)
    print(metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the pyfunc and register it with express packaging
# MAGIC
# MAGIC Per the express docs: log **without** `registered_model_name`, because that path doesn't accept `env_pack`.
# MAGIC Then call `mlflow.register_model(..., env_pack=...)`.

# COMMAND ----------

import pickle

from mlflow.utils.env_pack import EnvPackConfig

from forecaster import TFTForecaster

params_path = "/tmp/tft/dataset_params.pkl"
with open(params_path, "wb") as f:
    pickle.dump(params, f)

# The request: each series' last 24 months of history plus the 6 held-out months as the horizon.
# Two series keep the example small. 02 sends every series.
window = cfg.MAX_ENCODER_LENGTH + cfg.MAX_PREDICTION_LENGTH
request = (
    spark.table(table)
    .filter(F.col("time_idx") > max_time_idx - window)
    .select(*cfg.COLUMNS)
    .toPandas()
)
input_example = request.merge(request[cfg.GROUP_IDS].drop_duplicates().head(2), on=cfg.GROUP_IDS)

with mlflow.start_run(run_id=run.info.run_id):
    model_info = mlflow.pyfunc.log_model(
        name="tft_forecaster",
        python_model=TFTForecaster(),
        artifacts={"checkpoint": checkpoint.best_model_path, "dataset_params": params_path},
        code_paths=["forecaster.py", "loaders.py", "tft_config.py"],
        input_example=input_example,
    )
    # Expected output for 02's endpoint check: local predictions for every series
    expected = mlflow.pyfunc.load_model(model_info.model_uri).predict(request)
    mlflow.log_text(request.to_json(orient="records"), "serving_check/request.json")
    mlflow.log_text(expected.to_json(orient="records"), "serving_check/expected.json")

mlflow.set_registry_uri("databricks-uc")
t0 = time.perf_counter()
model_version = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=model_name,
    env_pack=EnvPackConfig(name="databricks_model_serving"),
    tags={"load_mode": load_mode},
)
register_seconds = time.perf_counter() - t0
with mlflow.start_run(run_id=run.info.run_id):
    mlflow.log_metric("register_seconds", register_seconds)
print(f"registered {model_name} v{model_version.version} in {register_seconds:.0f}s (express env pack)")
display(expected.head(12))
