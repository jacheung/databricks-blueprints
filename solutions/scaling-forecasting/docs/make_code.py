"""Builds docs/code.svg: the two per-group UDF examples side by side. Example 1 fits, forecasts and writes forecasts
to Delta; Example 2 fits, serializes and writes one model per group to a feature table. No flows;
highlighted lines (marked "+" below) are where the two differ.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_code.py [--theme databricks-dark] [--png]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import Diagram, args  # noqa: E402

FORECAST = '''\
import pandas as pd
from prophet import Prophet

# 1. The UDF: one group's rows in, that group's forecast out
def forecast_group(pdf: pd.DataFrame) -> pd.DataFrame:
    model = Prophet().fit(pdf[["ds", "y"]])           # fit
+    future = model.make_future_dataframe(periods=14,
+                                         include_history=False)
+    forecast = model.predict(future)[["ds", "yhat"]]  # forecast
+    forecast["group"] = pdf["group"].iloc[0]
+    return forecast

# 2. Apply it: Spark fits every group in parallel
forecasts = (df.repartition("group")
               .groupBy("group")
               .applyInPandas(forecast_group,
+                   schema="ds timestamp, yhat double, group string"))

# 3. Write the forecasts to Delta
+(forecasts.write.mode("overwrite")
+          .saveAsTable("main.forecasting.prophet_forecasts"))'''

SAVE = '''\
import pandas as pd
+from datetime import datetime, timezone
+from databricks.feature_engineering import FeatureEngineeringClient
from prophet import Prophet
+from prophet.serialize import model_to_json

+models_table = "main.forecasting.prophet_models"
+fe = FeatureEngineeringClient()

# 1. The UDF: one group's rows in, its fitted + serialized model out
def train_group(pdf: pd.DataFrame) -> pd.DataFrame:
    model = Prophet().fit(pdf[["ds", "y"]])       # fit
+    model_json = model_to_json(model)             # serialize
+    # optional: strip training data from the model first to shrink it
+    trained_at = datetime.now(timezone.utc).replace(tzinfo=None)
+    return pd.DataFrame({"group": [pdf["group"].iloc[0]],
+                         "model_json": [model_json],
+                         "trained_at": [trained_at]})  # optional logging

# 2. Apply it: Spark fits every group in parallel
models = (df.repartition("group")
            .groupBy("group")
            .applyInPandas(train_group,
+                schema="group string, model_json string, trained_at timestamp"))

# 3. Write to a feature table: PK = group, feature = model_json
+if not spark.catalog.tableExists(models_table):
+    fe.create_table(name=models_table, primary_keys=["group"],
+                    schema=models.schema,
+                    description="One serialized model per group.")
+    spark.sql(f"ALTER TABLE {models_table} SET TBLPROPERTIES "
+              "('delta.enableChangeDataFeed' = 'true')")
+fe.write_table(name=models_table, df=models, mode="merge")'''

opt = args(Path(__file__).parent / "code.svg", theme="databricks-dark")
GAP, M, TOP, SIZE = 20, 20, 82, 15  # TOP: where the code blocks start, under the titles; SIZE: code + subtitle px

def sections(src):
    """Split at the "# 1.", "# 2.", ... step comments, so matching steps can share a row."""
    out = [[]]
    for line in src.splitlines():
        if line.lstrip("+").startswith("# ") and line.lstrip("+")[2:3].isdigit():
            out.append([])
        out[-1].append(line)
    return out


# pad each section of either example with blank lines so both blocks reach each step on the same row
a, b = sections(FORECAST), sections(SAVE)
assert len(a) == len(b), "both examples need the same numbered steps"
blocks = [sum((s + [""] * (max(len(s), len(t)) - len(s)) for s, t in zip(x, y)), []) for x, y in ((a, b), (b, a))]
n = len(blocks[0])


def clean(lines):
    """Drop the "+" marks; return (lines, indices of the marked lines)."""
    marked = {j for j, line in enumerate(lines) if line.startswith("+")}  # "+" marks where the examples differ
    return [line[1:] if j in marked else line for j, line in enumerate(lines)], marked


blocks = [clean(b) for b in blocks]
d = Diagram(0, 0, opt.theme)  # sized below, once the code is measured
CW = max(d.code_width(lines, SIZE) for lines, _ in blocks)  # both blocks as wide as the longest line
d.W, d.H = round(2 * M + 2 * CW + GAP), round(TOP + d.code_height(n, SIZE) + M)
for i, (name, sub, (lines, marked)) in enumerate([
        ("1 · FIT AND FORECAST", "fit → forecast → Delta table · every run retrains", blocks[0]),
        ("2 · FIT AND SAVE", "fit → serialize → feature table · Delta versions each retrain", blocks[1])]):
    x = M + i * (CW + GAP)
    d.title(x + CW / 2, 36, name, "accent", size=18)
    d.sub(x + CW / 2, 60, sub, size=SIZE)
    d.code(x, TOP, CW, lines, highlight=marked, size=SIZE)

d.save(opt.out, png=opt.png)
