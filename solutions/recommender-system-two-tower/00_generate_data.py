# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Generate the shopping history
# MAGIC
# MAGIC Run on serverless environment 4 with `pyarrow==18.1.0` (included in the job).
# MAGIC Use a dedicated schema. This notebook replaces seven tables there.
# MAGIC The catalog comes from Amazon ESCI. Profiles, prices, launch dates and interactions are simulated.

# COMMAND ----------

import json
import re
import tempfile
from pathlib import Path

from lib.data.build import manifest, stage_tables
from lib.data.catalog import build_catalog
from lib.data.simulator import simulate

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
if not all(re.fullmatch(r"[\w-]+", name) for name in (catalog, schema)):
    raise ValueError("Supply a catalog and dedicated schema using letters, digits, underscores or hyphens.")

namespace = f"`{catalog}`.`{schema}`"
spark.conf.set("spark.sql.session.timeZone", "UTC")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {namespace}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {namespace}.two_tower_inputs")
volume = Path("/Volumes") / catalog / schema / "two_tower_inputs"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Select the same 10,000 queries on every run
# MAGIC Check both ESCI files against their Git LFS checksums, including cached copies.
# MAGIC Exact and substitute matches vote on product categories. Frozen title labels cover the remaining items.

# COMMAND ----------

tables = build_catalog(volume)
for name, table in tables.items():
    print(name, len(table))
display(tables["products"].select(["product_id", "title", "category", "price", "launch_date"]).slice(0, 5).to_pandas())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Simulate 180 days of search and browsing
# MAGIC Region and age shift which categories a user favours; each user also has their own categories, brand and price level.
# MAGIC Activity is long-tailed, 30% of users sign up during the history, and browsing favours popular items. Guests have no user ID.
# MAGIC A session can end without a purchase. Each completed checkout produces one order.
# MAGIC The last 14 days are held out. Use the split in `sim_sessions` for evaluation only.
# MAGIC Never pass the planted intent columns to a tower.

# COMMAND ----------

history = simulate(tables, n_users=20_000, n_sessions=200_000)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publish the tables
# MAGIC Stage Parquet in the volume to avoid sending the entire history in a Spark Connect request.
# MAGIC Keep change data feed enabled for future session features. Log build inputs and logical row hashes.

# COMMAND ----------

with tempfile.TemporaryDirectory(dir=volume) as staging:
    stats = stage_tables(Path(staging), tables, history)
    for name, expected in stats.items():
        target = f"{namespace}.`{name}`"
        frame = spark.read.parquet(f"{staging}/{name}.parquet")
        writer = frame.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
        if name == "session_events":
            writer = writer.option("delta.enableChangeDataFeed", "true")
        writer.saveAsTable(target)
        if spark.table(target).count() != expected["rows"]:
            raise RuntimeError(f"Unexpected row count for {target}")

print(json.dumps(manifest(stats), indent=2))

# COMMAND ----------

display(spark.sql(f"""
    SELECT s.split, e.event_type, count(*) AS events, count(DISTINCT e.session_id) AS sessions
    FROM {namespace}.session_events e JOIN {namespace}.sim_sessions s USING (session_id)
    GROUP BY s.split, e.event_type ORDER BY s.split, e.event_type
"""))
