"""Builds docs/invoke.svg: invoking the router, offline (Example 4, batch) beside online (Example 5, serving), in the
same style as docs/code.svg. Both continue from Example 3. Highlighted lines (marked "+" below) are where they differ.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_invoke.py [--theme databricks-dark] [--png]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import Diagram, args  # noqa: E402

OFFLINE = '''\
import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
+from pyspark.sql import functions as F

models_table = "main.forecasting.prophet_models"   # written by Example 2
router_name = "main.forecasting.prophet_router"    # registered in Example 3
fe = FeatureEngineeringClient()
versions = mlflow.MlflowClient().search_model_versions(f"name='{router_name}'")
version = max(int(v.version) for v in versions)     # latest router version

# 1. Requests: keys only, no model_json
+requests = spark.table(models_table).select("group").withColumn("horizon", F.lit(14))

# 2. Score: FE joins model_json from the Delta table, then calls Router.predict
+result_type = "struct<group:string, ds:array<string>, yhat:array<double>>"
+forecasts = (fe.score_batch(model_uri=f"models:/{router_name}/{version}",
+                            df=requests, result_type=result_type)
+               .select("prediction.*"))

# 3. Write the forecasts to Delta
+forecasts.write.mode("overwrite").saveAsTable("main.forecasting.router_forecasts")'''

ONLINE = '''\
import mlflow
+from datetime import timedelta
from databricks.feature_engineering import FeatureEngineeringClient
+from databricks.sdk import WorkspaceClient
+from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

models_table = "main.forecasting.prophet_models"   # written by Example 2
router_name = "main.forecasting.prophet_router"    # registered in Example 3
endpoint = "forecasting-router"
fe, w = FeatureEngineeringClient(), WorkspaceClient()
versions = mlflow.MlflowClient().search_model_versions(f"name='{router_name}'")
version = max(int(v.version) for v in versions)     # latest router version

# 1. Publish the feature table to Lakebase (uses Example 2's change data feed)
+fe.create_online_store(name="forecasting-store", capacity="CU_1")  # wait for AVAILABLE
+store = fe.get_online_store(name="forecasting-store")
+fe.publish_table(online_store=store, source_table_name=models_table,
+                 online_table_name=f"{models_table}_online",
+                 publish_mode="TRIGGERED")

# 2. Serve the router: one endpoint in front of every group's model
+served = ServedEntityInput(entity_name=router_name, entity_version=str(version),
+                           workload_size="Small", scale_to_zero_enabled=False)
+w.serving_endpoints.create_and_wait(
+    endpoint, timeout=timedelta(minutes=45),
+    config=EndpointCoreConfigInput(name=endpoint, served_entities=[served]))

# 3. Request: keys only; the endpoint looks up model_json in Lakebase by group
+response = w.serving_endpoints.query(
+    endpoint, dataframe_records=[{"group": "store_42", "horizon": 14}])
+forecast = response.predictions[0]   # {"group": ..., "ds": [...], "yhat": [...]}'''

opt = args(Path(__file__).parent / "invoke.svg", theme="databricks-dark")
GAP, M, TOP, SIZE = 20, 20, 82, 15  # TOP: where the code blocks start, under the titles; SIZE: code + subtitle px


def sections(src):
    """Split at the "# 1.", "# 2.", ... step comments, so matching steps can share a row."""
    out = [[]]
    for line in src.splitlines():
        if line.lstrip("+").startswith("# ") and line.lstrip("+")[2:3].isdigit():
            out.append([])
        out[-1].append(line)
    return out


def clean(lines):
    """Drop the "+" marks; return (lines, indices of the marked lines)."""
    marked = {j for j, line in enumerate(lines) if line.startswith("+")}
    return [line[1:] if j in marked else line for j, line in enumerate(lines)], marked


# pad each section of either example with blank lines so both blocks reach each step on the same row
a, b = sections(OFFLINE), sections(ONLINE)
assert len(a) == len(b), "both examples need the same numbered steps"
blocks = [clean(sum((s + [""] * (max(len(s), len(t)) - len(s)) for s, t in zip(x, y)), []))
          for x, y in ((a, b), (b, a))]
n = len(blocks[0][0])

d = Diagram(0, 0, opt.theme)  # sized below, once the code is measured
CW = max(d.code_width(lines, SIZE) for lines, _ in blocks)  # both blocks as wide as the longest line
d.W, d.H = round(2 * M + 2 * CW + GAP), round(TOP + d.code_height(n, SIZE) + M)
for i, (name, sub, (lines, marked)) in enumerate([
        ("4 · OFFLINE (BATCH)", "score_batch joins each group's model_json from the Delta feature table", blocks[0]),
        ("5 · ONLINE (SERVING)", "the endpoint looks up each group's model_json in the Lakebase online store",
         blocks[1])]):
    x = M + i * (CW + GAP)
    d.title(x + CW / 2, 36, name, "accent", size=18)
    d.sub(x + CW / 2, 60, sub, size=SIZE)
    d.code(x, TOP, CW, lines, highlight=marked, size=SIZE)

d.save(opt.out, png=opt.png)
