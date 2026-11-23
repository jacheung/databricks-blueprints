# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Generate stallion-shaped sales data in Unity Catalog
# MAGIC
# MAGIC Run this on **serverless (CPU)**; there's nothing here for a GPU to do. It builds a synthetic version of the
# MAGIC [stallion](https://pytorch-forecasting.readthedocs.io/en/v1.4.0/tutorials/stallion.html) beverage dataset:
# MAGIC monthly volume per (agency, sku), plus the tutorial's covariates and engineered features.
# MAGIC
# MAGIC * Spark column expressions do all the work. Randomness comes from `xxhash64`, so the output is deterministic and
# MAGIC   needs no UDFs or driver-side pandas. Scale it with the widgets: the defaults (14 × 25 × 60 ≈ 21k rows) match
# MAGIC   stallion, and 400 agencies gives 10k series (600k rows).
# MAGIC * `shard` assigns each whole series to one of `num_shards` buckets, and the table is liquid-clustered on it. The
# MAGIC   chunked loader reads one shard at a time, so each read only touches that shard's files.

# COMMAND ----------

dbutils.widgets.text("catalog", "serverless_stable_jon_cheung_catalog", "Catalog")
dbutils.widgets.text("schema", "tft_express_ucdataset", "Schema")
dbutils.widgets.text("table", "stallion_sales", "Table")
dbutils.widgets.text("num_agencies", "14", "Agencies")
dbutils.widgets.text("num_skus", "25", "SKUs")
dbutils.widgets.text("num_months", "60", "Months")
dbutils.widgets.text("num_shards", "16", "Shards")
dbutils.widgets.text("seed", "42", "Seed")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
num_agencies = int(dbutils.widgets.get("num_agencies"))
num_skus = int(dbutils.widgets.get("num_skus"))
num_months = int(dbutils.widgets.get("num_months"))
num_shards = int(dbutils.widgets.get("num_shards"))
seed = int(dbutils.widgets.get("seed"))
table = f"{catalog}.{schema}.{dbutils.widgets.get('table')}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

# COMMAND ----------

import math

from pyspark.sql import Window
from pyspark.sql import functions as F


def uniform(*cols, salt: str):
    """Deterministic U(0, 1) from the given columns, the seed and a salt (one independent stream per salt)."""
    return F.pmod(F.xxhash64(*cols, F.lit(seed), F.lit(salt)), F.lit(1_000_003)) / F.lit(1_000_003.0)


def normal(*cols, salt: str):
    """Deterministic N(0, 1) via Box-Muller."""
    u1 = F.greatest(uniform(*cols, salt=salt + "_1"), F.lit(1e-9))
    u2 = uniform(*cols, salt=salt + "_2")
    return F.sqrt(-2 * F.log(u1)) * F.cos(2 * math.pi * u2)


# Per-agency attributes: demographics and climate
agencies = (
    spark.range(num_agencies)
    .withColumnRenamed("id", "agency_id")
    .withColumn("agency", F.format_string("Agency_%02d", F.col("agency_id") + 1))
    .withColumn("avg_population_2017", F.round(2e4 + 2e6 * F.pow(uniform("agency_id", salt="pop"), 2)))
    .withColumn("avg_yearly_household_income_2017", F.round(9e4 + 1.6e5 * uniform("agency_id", salt="inc")))
    .withColumn("temp_offset", 8 * normal("agency_id", salt="temp"))
)

# Per-SKU attributes: price point, size and promo sensitivity
skus = (
    spark.range(num_skus)
    .withColumnRenamed("id", "sku_id")
    .withColumn("sku", F.format_string("SKU_%02d", F.col("sku_id") + 1))
    .withColumn("base_price", 800 + 2200 * uniform("sku_id", salt="price"))
    .withColumn("sku_scale", F.exp(1.5 * normal("sku_id", salt="size")))
    .withColumn("elasticity", 1 + 3 * uniform("sku_id", salt="elastic"))
)

# Monthly calendar from 2013-01, holidays as the tutorial's "-" / name categoricals
holiday_months = {
    "easter_day": 4, "good_friday": 4, "new_year": 1, "christmas": 12, "labor_day": 5,
    "independence_day": 9, "revolution_day_memorial": 11, "beer_capital": 8, "music_fest": 3,
}
months = (
    spark.range(num_months)
    .withColumnRenamed("id", "time_idx")
    .withColumn("date", F.add_months(F.lit("2013-01-01").cast("date"), F.col("time_idx").cast("int")))
    .withColumn("month_num", F.month("date"))
    .withColumn("year_num", F.year("date"))
    .withColumn("month", F.col("month_num").cast("string"))
)
for name, m in holiday_months.items():
    months = months.withColumn(name, F.when(F.col("month_num") == m, F.lit(name)).otherwise(F.lit("-")))
months = (
    months
    .withColumn("regional_games", F.when((F.col("year_num") % 4 == 1) & (F.col("month_num") == 6), "regional_games").otherwise("-"))
    .withColumn("fifa_u_17_world_cup", F.when((F.col("year_num") == 2015) & (F.col("month_num") == 10), "fifa_u_17_world_cup").otherwise("-"))
    .withColumn("football_gold_cup", F.when((F.col("year_num") % 2 == 1) & (F.col("month_num") == 7), "football_gold_cup").otherwise("-"))
)

# COMMAND ----------

season = F.sin(2 * math.pi * (F.col("month_num") - 4) / 12)  # peaks in summer
is_holiday = sum(F.when(F.col(c) != "-", 1).otherwise(0) for c in [*holiday_months, "regional_games", "fifa_u_17_world_cup", "football_gold_cup"])

sales = (
    agencies.crossJoin(skus).crossJoin(months)
    .withColumn("avg_max_temp", F.round(24 + F.col("temp_offset") + 7 * season + normal("agency_id", "time_idx", salt="tnoise"), 2))
    # prices drift up 2%/year, and about 30% of months run a 5–25% promotion
    .withColumn("price_regular", F.round(F.col("base_price") * (1 + 0.02 * (F.col("year_num") - 2013)) * (1 + 0.03 * normal("agency_id", "sku_id", "time_idx", salt="pnoise")), 2))
    .withColumn("discount_in_percent", F.when(uniform("agency_id", "sku_id", "time_idx", salt="promo") < 0.3, F.round(5 + 20 * uniform("agency_id", "sku_id", "time_idx", salt="depth"), 2)).otherwise(F.lit(0.0)))
    .withColumn("price_actual", F.round(F.col("price_regular") * (1 - F.col("discount_in_percent") / 100), 2))
    .withColumn("discount", F.round(F.col("price_regular") - F.col("price_actual"), 2))
    # volume = series base × season (temp-amplified) × promo lift × holiday lift × trend × log-normal noise
    .withColumn("series_base", 400 * F.col("sku_scale") * (F.col("avg_population_2017") / 1e6 + 0.2) * F.exp(0.6 * normal("agency_id", "sku_id", salt="base")))
    .withColumn(
        "volume",
        F.round(
            F.col("series_base")
            * (1 + 0.25 * season + 0.01 * (F.col("avg_max_temp") - 24))
            * (1 + F.col("elasticity") * F.col("discount_in_percent") / 100)
            * (1 + 0.15 * is_holiday)
            * (1 + 0.01 * F.col("time_idx") / 12)
            * F.exp(0.15 * normal("agency_id", "sku_id", "time_idx", salt="vnoise")),
            4,
        ),
    )
    # the tutorial's engineered features
    .withColumn("log_volume", F.log(F.col("volume") + 1e-8))
    .withColumn("avg_volume_by_sku", F.avg("volume").over(Window.partitionBy("time_idx", "sku")))
    .withColumn("avg_volume_by_agency", F.avg("volume").over(Window.partitionBy("time_idx", "agency")))
    .withColumn("industry_volume", F.round(F.sum("volume").over(Window.partitionBy("time_idx")) * 40, 0))
    .withColumn("soda_volume", F.round(F.col("industry_volume") * (0.12 + 0.01 * season), 0))
    .withColumn("shard", F.pmod(F.xxhash64("agency", "sku"), F.lit(num_shards)).cast("int"))
    .drop("agency_id", "sku_id", "temp_offset", "base_price", "sku_scale", "elasticity", "series_base", "month_num", "year_num")
)

# COMMAND ----------

sales.createOrReplaceTempView("stallion_sales_generated")
spark.sql(f"CREATE OR REPLACE TABLE {table} CLUSTER BY (shard) AS SELECT * FROM stallion_sales_generated")
spark.sql(f"OPTIMIZE {table}")
display(spark.table(table).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checks

# COMMAND ----------

df = spark.table(table)
expected_rows = num_agencies * num_skus * num_months
actual_rows = df.count()
assert actual_rows == expected_rows, (actual_rows, expected_rows)

null_counts = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
assert not any(null_counts.values()), {c: n for c, n in null_counts.items() if n}

shards_per_series = df.groupBy("agency", "sku").agg(F.countDistinct("shard").alias("n")).agg(F.max("n")).first()[0]
assert shards_per_series == 1, "every series must live in exactly one shard"

display(df.groupBy("shard").agg(F.countDistinct("agency", "sku").alias("series"), F.count("*").alias("rows")).orderBy("shard"))
print(f"{table}: {actual_rows:,} rows, {num_agencies * num_skus:,} series, {num_shards} shards")
