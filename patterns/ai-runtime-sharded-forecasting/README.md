# TFT on AI Runtime: load from Unity Catalog, train, express-deploy

![A UC table loads either all at once with toPandas, which works up to about 50M rows on an A10, or as an iterable of map-style TimeSeriesDataSet shards of whole series, with memory flat at about 1.7 GiB. Both feed one Trainer.fit on an A10, then express registration with env_pack and a GPU Model Serving endpoint](docs/loaders.svg)

## Question

How do you take the pytorch-forecasting [stallion TFT tutorial](https://pytorch-forecasting.readthedocs.io/en/v1.4.0/tutorials/stallion.html)
end to end on Databricks, from a Unity Catalog table through serverless GPU training (AI Runtime) to a served model,
both when the table fits in memory and when it doesn't?

## Takeaway

**Both loaders train the tutorial's TFT on one A10 and beat the baseline. One express registration (about 32 s)
gives a GPU endpoint that was ready in 7.3 min and matches local predictions to within 2e-5.** On an A10, in-memory
loading works up to about **50M rows**. It needs about 0.9 GB per million rows, and the A10's container limit is
51 GiB, so a 60M-row table ran out of memory. The chunked loader held about 1.7 GB from 6M to 60M rows. Use
in-memory below that line (it's simpler and faster), and chunked above it.

### Loading crossover on an A10 (loading only, `03_loading_crossover`)

Peak process RSS to load the table and build what training consumes, on a 51 GiB container. For in-memory that's
`toPandas()` → TimeSeriesDataSet → 50 batches. For chunked it's the fit pass over all shards → stream 4 shards.
Shards hold about 500k rows each.

| Rows (series × 60 mo) | In-memory peak RSS | In-memory result | Chunked RSS after fit pass / streaming | Chunked result |
|---|---|---|---|---|
| 6M (100k series) | 6.4 GiB | OK, 1.8 min | 1.45 / 1.36 GiB | OK |
| 15M (250k) | 14.9 GiB | OK, 5.8 min | not run | |
| 24M (400k) | 22.7 GiB | OK, 5.6 min | 1.53 / 1.58 GiB | OK |
| 36M (600k) | 33.5 GiB | OK, 13.4 min | not run | |
| 60M (1M) | `toPandas` peaked at 46.4 GiB, then the TimeSeriesDataSet build was **killed: "Execution ran out of memory"** | **fails** | 1.64 / 1.68 GiB | OK (fit pass 13.8 min) |

- **In-memory grows linearly.** Peak ≈ 1.0 GiB + 0.90 GiB per million rows. `toPandas()` briefly holds the Arrow
  result and the pandas frame together, and TimeSeriesDataSet then adds its tensors and window index. Against
  the 51 GiB container limit, that puts the ceiling near 55M rows. Leave headroom and treat **about 50M rows (about
  830k series × 60 months)** as the A10 crossover.
- **Chunked stays flat.** RSS across the 120 shard reads of the 60M table went from 1.1 to 1.97 GiB, and the
  per-shard peak is set by shard size, not table size. Its cost is time: every epoch re-reads every shard.
- The cutoff scales with the container limit. Measured on the other AI Runtime accelerators:

| `hardware_accelerator` | Host RAM | Container limit (the OOM line) | vCPUs | GPU | In-memory ceiling at ~0.9 GiB / M rows |
|---|---|---|---|---|---|
| `GPU_1xA10` | 62 GB | **51 GiB** | 16 | 1× A10G, 23 GB | ~55M rows |
| `GPU_1xH100` | 250 GB | **225 GiB** | 16 | 1× H100, 80 GB | ~250M rows (extrapolated) |
| `GPU_8xH100` | 2,000 GB | **1,800 GiB** | 192 | 8× H100, 80 GB each | ~2B rows (extrapolated) |

  These come from a probe notebook (psutil, cgroup `memory.limit_in_bytes`, `nvidia-smi`). The docs list GPU
  memory only. The data all lives in host (CPU) RAM, and only each batch moves to the GPU.

### Training runs

Measured on `fevm-serverless-stable`, AI Runtime 1× A10, `databricks_ai_v4`, one run per row:

| Table | Mode | Val MAE (baseline) | Load | Train samples/s | Peak RSS | Wall clock |
|---|---|---|---|---|---|---|
| 350 series × 60 mo (21k rows), 50 epochs, batch 128 | in-memory | **547** (1,046) | 6.5 s | 463 | 2.39 GB | 38 min |
| | chunked, 16 shards | 680 (1,046) | 27.9 s | 295 | 2.95 GB | 60 min |
| 10k series × 60 mo (600k rows), 2 epochs, batch 1024 | in-memory | 629 (884) | 18.1 s | 1,194 | 3.17 GB | 18 min |
| | chunked, 32 shards | **610** (884) | 52.4 s | 1,071 | 3.90 GB | 21 min |

| Express deployment (model v1) | |
|---|---|
| `register_model(env_pack=...)` | 32 s |
| Endpoint create → READY (`GPU_SMALL`) | 7.3 min |
| Served vs local predictions, 350 series | max relative diff 2.0e-05 |
| Latency, warm, called from a laptop | 1 series: ~280 ms median · 350 series: ~1.6 s median |

What the numbers say:

- **The two paths see identical data.** The baseline MAE is the same to the last digit in both modes, at both sizes,
  so the validation windows match exactly. The local tests show the same for training samples and fitted parameters.
- **Accuracy depends on the shuffle, not on correctness.** At 350 series, each of the 16 shards holds about 22 series,
  so a batch only mixes series from one shard. Chunked lost there (680 vs 547). At 10k series, each shard holds about
  312 series, and chunked matched in-memory (610 vs 629). Each row is a single run, so part of the gap is seed noise.
- **Chunking costs throughput.** It runs 10–35% slower, because every epoch re-reads each shard through Spark and
  rebuilds its TimeSeriesDataSet. The relative cost shrinks as shards get bigger.
- **Memory isn't the story at training-run sizes.** The process starts at about 2.3 GB (torch, CUDA, Lightning,
  Spark Connect), and even the 600k-row table is about 150 MB in pandas. See the crossover above for where memory
  decides. The chunked training rows also predate the cache-release fix below, which is part of why chunked peaked
  higher.
- **Serving latency is mostly pytorch-forecasting overhead.** `TFT.predict` builds a Lightning `Trainer` on every
  call. Serving the bare `nn.Module` would cut latency, at the cost of reimplementing the output decoding.

Why the design looks like this (by construction, and checked by the local tests in `tests/`):

- **The paths differ only in loading.** pytorch-forecasting's `TimeSeriesDataSet` is in-memory only: it converts the
  whole DataFrame to tensors (`self.data`), and its `(series, start)` window index points into RAM. For data that
  doesn't fit, the library's own advice is to use prefitted encoders and scalers and rotate through chunks. The
  chunked loader does that:
  1. **Fit pass.** Read the shards once, fit a TimeSeriesDataSet on each, and merge the results. Per-series
     target-normalizer rows are concatenated (a series never spans shards) and StandardScaler moments are pooled.
     The tests check this matches a full-frame fit exactly.
  2. **Train.** Stream the shards in random order and build a TimeSeriesDataSet per shard from those parameters.
     Every training sample is identical to the full-frame one (also tested). Memory holds about two shards.
- **One model, one `trainer.fit`.** The chunk loop sits inside the data pipeline, not around training:
  ```python
  class ChunkedSeriesDataset(IterableDataset):
      def __iter__(self):
          for k in rng.permutation(shards):                       # new order each epoch
              chunk = spark.table(t).filter(F.col("shard") == k).toPandas()
              ds = TimeSeriesDataSet.from_parameters(params, chunk)
              yield from ds.to_dataloader(train=True, batch_size=128)
  trainer.fit(model, ChunkedSeriesDataset(...).to_dataloader())
  ```
  Every chunk produces tensors with the same layout and encodings, so the same weights and optimizer state keep
  training across chunks. The per-chunk TimeSeriesDataSet is only a batch factory.
- **Express deployment** means logging a pyfunc from AI Runtime, then
  `mlflow.register_model(..., env_pack="databricks_model_serving")`. The endpoint reuses the training notebook's
  environment instead of building an image. Serving compute has to match registration compute, so a model registered
  on AI Runtime serves on GPU (`GPU_SMALL`).

**Conditions and limits**

- **pytorch-forecasting keeps every TimeSeriesDataSet alive.** Several properties use a class-level
  `functools.lru_cache` keyed on `self`, such as `target_names` and `_group_ids`. Without a fix, the chunked loader
  retained about 140 MB per shard read, and grew to 17.4 GiB over the 60M table's fit pass.
  `loaders.release_dataset_caches()` clears those caches after each chunk, and `tests/` asserts no chunk datasets
  survive. Anything else that builds many TimeSeriesDataSets in one process needs the same fix.
- **Batch building is CPU-bound in both paths.** Streaming took about 220 s per 500k-row shard (about 2.2k
  samples/s): TimeSeriesDataSet assembles each window in Python, with `num_workers=0`. A full epoch over 60M rows
  would take hours on one core. At that scale, add DataLoader workers per chunk (left out here).

- The chunked path shuffles within a shard, and shard order is random each epoch. Shuffling is coarser than a global
  shuffle, so keep shards small relative to the data (`num_shards`).
- Both paths read through Spark Connect, so UC row filters and column masks apply.
  [UCDataset](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/load-uc-tables)
  (Beta) was considered and not used. It's a row-oriented `IterableDataset` with a fixed order, no random access, and
  no support for row filters or column masks. Windowed time series would mean hand-building TFT's inputs. It fits
  better where one row is one training example.
- The tutorial caps each epoch at `limit_train_batches=50`. Here both paths train full epochs, so they see the same
  samples. The 350-series runs hit `max_epochs=50` without early stopping, so both were still improving.
- The tutorial's `optimizer="ranger"` needs `pytorch_optimizer`, which 01 installs.

## Which loader when

![Top path: the UC table is read as-is with toPandas into one map-style TimeSeriesDataSet that indexes every window in RAM. Bottom path: a prep step shards whole series with hash(agency, sku) % N and CLUSTER BY shard, then a fit pass builds global encoders and scalers. ChunkedSeriesDataset, an IterableDataset, then loads one shard at a time with filter(shard == k).toPandas into a map-style dataset built from the fitted parameters, looping to the next shard. Both feed one Trainer.fit. Swap from top to bottom at about 50M rows on an A10, against its 51 GiB container limit](docs/map_vs_iterable.svg)

| | In-memory (`load_mode=in_memory`) | Chunked (`load_mode=chunked`) |
|---|---|---|
| Read | `spark.table(t).toPandas()` once | one fit pass, then `filter(shard == k).toPandas()` per shard per epoch |
| Data in memory | whole table, plus its tensors | about two shards, plus their tensors (on top of the ~2.3 GB process baseline either way) |
| Shuffle | global | within a shard, with random shard order |
| Extra I/O | none | the fit pass, then one table read per epoch |
| Use when | the table fits in the GPU node's RAM | it doesn't |

## Files

| File | Runs on | What it does |
|---|---|---|
| `00_generate_data.py` | serverless (CPU) | Spark-generated stallion-shaped data → `stallion_sales`, with `shard`, `CLUSTER BY (shard)` |
| `01_train_and_log.py` | AI Runtime, 1× A10 | load (`load_mode`), Baseline + TFT + `lightning.Trainer`, log pyfunc, register with `env_pack` |
| `02_deploy_and_query.py` | serverless | GPU endpoint, query, compare with local predictions |
| `03_loading_crossover.py` | AI Runtime, 1× A10 | loading only, one (table, mode) per run; logs memory per stage to `loading_crossover_log` |
| `99_cleanup.py` | serverless | delete the endpoint; optionally drop the schema |
| `tft_config.py` | shared | the tutorial's dataset and model settings |
| `loaders.py` | shared | `load_in_memory`, `fit_parameters`, `ChunkedSeriesDataset` |
| `forecaster.py` | shared | `TFTForecaster` pyfunc used for serving |
| `tests/` | local | parity tests (chunked vs full frame) and a train → pyfunc → predict smoke test |

## How to run

**Prerequisites:** a workspace with AI Runtime (serverless GPU) and Model Serving GPU capacity; `CREATE SCHEMA` on
the catalog; permission to create serving endpoints. Defaults: catalog `serverless_stable_jon_cheung_catalog`,
schema `tft_express_ucdataset`. Change them in each notebook's widgets.

1. **`00_generate_data`** on serverless. The defaults (14 agencies × 25 SKUs × 60 months ≈ 21k rows) match stallion.
   For 10k series (600k rows), set `num_agencies=400`, `num_shards=32` and `table=stallion_sales_10k`.
2. **`01_train_and_log`** on AI Runtime, A10, with the Databricks AI environment. Run it with `load_mode=in_memory`,
   then again with `chunked`. Set `table` to match 00's. Each run logs `val_mae`, `baseline_val_mae`, `load_seconds`, `peak_rss_gb` and
   `train_samples_per_second` to the `ai-runtime-sharded-forecasting-runs` experiment, and registers a new version of
   `tft_stallion`.
3. **`02_deploy_and_query`** serves the latest version (or the `model_version` widget) on `GPU_SMALL` with
   `scale_to_zero_enabled=False`. It sends every series' last 30 months and checks the response against 01's local
   predictions.
4. **`03_loading_crossover`** (optional). Generate bigger tables with 00: 6M, 15M, 24M, 36M and 60M rows are
   `num_agencies` 4000, 10000, 16000, 24000 and 40000, with `num_shards` 12, 30, 48, 72 and 120. Then run 03 once
   per (`table`, `load_mode`) as separate jobs, so an OOM only kills its own run. Read the results from
   `loading_crossover_log`. Note that serverless retries an OOM-killed run once.
5. **`99_cleanup`.** The endpoint bills until it's deleted.

**Local tests** (CPU, no workspace needed):

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv "pytorch-forecasting==1.4.0" pytorch_optimizer "mlflow>=3.12" pytest
.venv/bin/python -m pytest tests
```
