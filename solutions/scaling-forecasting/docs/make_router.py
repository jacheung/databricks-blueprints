"""Builds docs/router.svg: Example 3, the router model, in the same style as docs/code.svg. Highlighted lines (marked
"+" below) are where it connects to the feature table that Example 2 writes.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_router.py [--theme databricks-dark] [--png] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import Diagram, args  # noqa: E402

ROUTER = '''\
import mlflow
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow.types.schema import Array, ColSpec, DataType, Schema
from prophet.serialize import model_from_json
from pyspark.sql import functions as F

+models_table = "main.forecasting.prophet_models"   # written by Example 2
router_name = "main.forecasting.prophet_router"
fe = FeatureEngineeringClient()

# 1. The router: one model in front of every group's model. It stores no weights;
#    each input row arrives with that group's model_json already looked up.
class Router(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input: pd.DataFrame) -> pd.DataFrame:
        out = []
        for group, horizon, model_json in model_input[["group", "horizon", "model_json"]].itertuples(index=False):
            if model_json is None: continue                                       # cold start / failed fit
            model = model_from_json(model_json)                                   # deserialize
            future = model.make_future_dataframe(periods=int(horizon), include_history=False)
            forecast = model.predict(future)                                      # forecast
            out.append({"group": group, "ds": forecast["ds"].astype(str).tolist(),
                        "yhat": forecast["yhat"].tolist()})
        return pd.DataFrame(out)

# 2. Bridge to the feature table: look up model_json by group
+keys = spark.table(models_table).select("group").withColumn("horizon", F.lit(14))
training_set = fe.create_training_set(
    df=keys,
+    feature_lookups=[FeatureLookup(table_name=models_table, lookup_key="group", feature_names=["model_json"])],
    label=None)

# 3. Log and register one router, with that lookup saved as its feature lineage
with mlflow.start_run(run_name="prophet_router"):
    fe.log_model(model=Router(), artifact_path="router", flavor=mlflow.pyfunc,
+                 training_set=training_set, registered_model_name=router_name,
                 output_schema=Schema([ColSpec(DataType.string, "group"),       # UC needs an output schema;
                                       ColSpec(Array(DataType.string), "ds"),     # FE can't infer one
                                       ColSpec(Array(DataType.double), "yhat")]), # without a label
                 extra_pip_requirements=["prophet==1.5.0"])'''

opt = args(Path(__file__).parent / "router.svg", theme="databricks-dark")
M, TOP, SIZE = 20, 82, 15  # TOP: where the code block starts, under the title; SIZE: code + subtitle px

raw = ROUTER.splitlines()
marked = {j for j, line in enumerate(raw) if line.startswith("+")}  # "+" marks where it meets the feature table
lines = [line[1:] if j in marked else line for j, line in enumerate(raw)]

d = Diagram(0, 0, opt.theme)  # sized below, once the code is measured
CW = d.code_width(lines, SIZE)
d.W, d.H = round(2 * M + CW), round(TOP + d.code_height(len(lines), SIZE) + M)
d.title(M + CW / 2, 36, "3 · ROUTER MODEL", "accent", size=18)
d.sub(M + CW / 2, 60, "one model in front of every group's model · highlighted lines connect to Example 2's feature table",
      size=SIZE)
d.code(M, TOP, CW, lines, highlight=marked, size=SIZE)

d.save(opt.out, png=opt.png, export=opt.export)
