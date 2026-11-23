# Databricks notebook source
# MAGIC %md
# MAGIC # 99 · Cleanup
# MAGIC
# MAGIC Deletes the serving endpoint, which bills while it exists. Set `drop_schema` to also drop the data and the
# MAGIC registered model.

# COMMAND ----------

dbutils.widgets.text("catalog", "serverless_stable_jon_cheung_catalog", "Catalog")
dbutils.widgets.text("schema", "tft_express_ucdataset", "Schema")
dbutils.widgets.text("endpoint_name", "tft-stallion-express", "Endpoint")
dbutils.widgets.dropdown("drop_schema", "false", ["false", "true"], "Drop schema")

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
endpoint_name = dbutils.widgets.get("endpoint_name")
if any(e.name == endpoint_name for e in w.serving_endpoints.list()):
    w.serving_endpoints.delete(endpoint_name)
    print(f"deleted endpoint {endpoint_name}")
else:
    print(f"no endpoint named {endpoint_name}")

if dbutils.widgets.get("drop_schema") == "true":
    fq_schema = f"{dbutils.widgets.get('catalog')}.{dbutils.widgets.get('schema')}"
    spark.sql(f"DROP SCHEMA IF EXISTS {fq_schema} CASCADE")
    print(f"dropped {fq_schema}")
