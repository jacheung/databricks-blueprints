# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Serve the express-registered TFT on a GPU endpoint, then query it
# MAGIC
# MAGIC Runs on any serverless notebook. The model was registered from AI Runtime with
# MAGIC `env_pack="databricks_model_serving"`, so the endpoint reuses that environment instead of building a container.
# MAGIC Express serving has to match the registration compute, so this is a GPU endpoint (`GPU_SMALL`, one A10).
# MAGIC
# MAGIC The endpoint stays on (`scale_to_zero_enabled=False`) and **bills until `99_cleanup` deletes it**.

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=3.12" "databricks-sdk>=0.102.0"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "serverless_stable_jon_cheung_catalog", "Catalog")
dbutils.widgets.text("schema", "tft_express_ucdataset", "Schema")
dbutils.widgets.text("model_name", "tft_stallion", "UC model name")
dbutils.widgets.text("model_version", "", "Version (blank = latest)")
dbutils.widgets.text("endpoint_name", "tft-stallion-express", "Endpoint")

model_name = f"{dbutils.widgets.get('catalog')}.{dbutils.widgets.get('schema')}.{dbutils.widgets.get('model_name')}"
endpoint_name = dbutils.widgets.get("endpoint_name")

import mlflow
from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
version = dbutils.widgets.get("model_version") or str(
    max(int(v.version) for v in client.search_model_versions(f"name='{model_name}'"))
)
model_version = client.get_model_version(model_name, version)
print(f"serving {model_name} v{version} (load_mode={model_version.tags.get('load_mode')})")

# COMMAND ----------

import time
from datetime import timedelta

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput, ServingModelWorkloadType

w = WorkspaceClient()
served = ServedEntityInput(
    name="tft-stallion",
    entity_name=model_name,
    entity_version=version,
    workload_type=ServingModelWorkloadType.GPU_SMALL,
    workload_size="Small",
    scale_to_zero_enabled=False,
)

t0 = time.perf_counter()
if any(e.name == endpoint_name for e in w.serving_endpoints.list()):
    w.serving_endpoints.update_config_and_wait(name=endpoint_name, served_entities=[served], timeout=timedelta(minutes=60))
else:
    w.serving_endpoints.create_and_wait(
        name=endpoint_name,
        config=EndpointCoreConfigInput(name=endpoint_name, served_entities=[served]),
        timeout=timedelta(minutes=60),
    )
ready_minutes = (time.perf_counter() - t0) / 60
print(f"{endpoint_name} READY in {ready_minutes:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query and compare with the local predictions from 01
# MAGIC
# MAGIC The request is each series' last 24 months plus the 6-month horizon. 01 logged it, together with what the
# MAGIC model returned locally on the GPU, under the run's `serving_check/` artifacts.

# COMMAND ----------

import json

import numpy as np
import pandas as pd

mlflow.set_tracking_uri("databricks")
artifacts = mlflow.artifacts.download_artifacts(run_id=model_version.run_id, artifact_path="serving_check")
request = pd.read_json(f"{artifacts}/request.json", orient="records", dtype=False)
expected = pd.read_json(f"{artifacts}/expected.json", orient="records", dtype={"agency": str, "sku": str})

t0 = time.perf_counter()
response = w.serving_endpoints.query(name=endpoint_name, dataframe_records=json.loads(request.to_json(orient="records")))
latency_ms = (time.perf_counter() - t0) * 1000
served_pred = pd.DataFrame(response.predictions)

keys = ["agency", "sku", "time_idx"]
merged = expected.merge(served_pred, on=keys, suffixes=("_local", "_served"))
assert len(merged) == len(expected), (len(merged), len(expected))
quantiles = [c for c in expected.columns if c.startswith("p")]
max_rel_diff = max(
    float(np.max(np.abs(merged[f"{q}_served"] - merged[f"{q}_local"]) / np.maximum(np.abs(merged[f"{q}_local"]), 1e-6)))
    for q in quantiles
)
assert max_rel_diff < 1e-3, max_rel_diff
print(f"{len(served_pred)} forecasts for {request.groupby(['agency', 'sku']).ngroups} series in {latency_ms:.0f} ms; "
      f"max relative diff vs local = {max_rel_diff:.2e}")
display(served_pred.head(12))
