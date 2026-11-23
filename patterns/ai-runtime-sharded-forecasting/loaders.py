"""Two ways to get a Unity Catalog table into pytorch-forecasting's TimeSeriesDataSet on AI Runtime.

TimeSeriesDataSet is in-memory only: it converts the whole DataFrame to tensors and indexes windows
into them. So:

* load_in_memory: `spark.table(...).toPandas()`, then one TimeSeriesDataSet. Use it when the table fits.
* Chunked: Spark serves whole series one shard at a time.
    - fit_parameters makes one pass over the shards and lets the library fit each chunk, then merges the
      chunks' fitted state. The result matches a full-frame fit: per-series target normalizer rows are
      concatenated, and StandardScaler moments are pooled.
    - ChunkedSeriesDataset streams batches built from those parameters. Memory stays at about two shards
      (the current one plus the prefetched one).

Spark is only touched through the `Reader` callables, so the tests can swap in pandas.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature
from torch.utils.data import DataLoader, IterableDataset

import tft_config as cfg


@dataclass
class Reader:
    read_shard: Callable[..., pd.DataFrame]  # (shard, max_time_idx=None) -> prepared pandas frame
    distinct: Callable[[list], dict]  # (columns) -> {column: distinct values}
    shards: list


def release_dataset_caches() -> None:
    """Let finished chunk datasets be garbage-collected.

    TimeSeriesDataSet caches several properties (`target_names`, `_group_ids`, ...) with a class-level
    `functools.lru_cache` keyed on `self`, so every instance stays referenced, along with its index and tensors.
    That's harmless for one in-memory dataset. A chunked loader builds one per shard per pass, so without this
    memory grows with the table. Clearing only drops cached values, which live datasets recompute on demand.
    """
    for member in vars(TimeSeriesDataSet).values():
        fn = member.fget if isinstance(member, property) else member
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()


def prepare(pdf: pd.DataFrame) -> pd.DataFrame:
    """Dtypes TimeSeriesDataSet expects: string categoricals as `category`, int64 time index."""
    for c in cfg.CATEGORICAL_COLUMNS:
        if c in pdf:
            pdf[c] = pdf[c].astype(str).astype("category")
    pdf["time_idx"] = pdf["time_idx"].astype("int64")
    return pdf.sort_values(cfg.GROUP_IDS + ["time_idx"]).reset_index(drop=True)


def spark_reader(spark, table: str) -> Reader:
    """Reader over a UC table with a `shard` column. Filters and projections are pushed down to Spark."""
    from pyspark.sql import functions as F

    base = spark.table(table)

    def read_shard(shard, max_time_idx=None):
        df = base.filter(F.col("shard") == int(shard))
        if max_time_idx is not None:
            df = df.filter(F.col("time_idx") <= int(max_time_idx))
        return prepare(df.select(*cfg.COLUMNS).toPandas())

    def distinct(columns):
        row = base.agg(*[F.collect_set(c).alias(c) for c in columns]).first()
        return {c: list(row[c]) for c in columns}

    shards = sorted(r["shard"] for r in base.select("shard").distinct().collect())
    return Reader(read_shard=read_shard, distinct=distinct, shards=shards)


def load_in_memory(pdf: pd.DataFrame, max_time_idx: int, **kw):
    """The tutorial's split: train up to the cutoff, validate on the last window of each series."""
    training = TimeSeriesDataSet(pdf[pdf.time_idx <= max_time_idx], **cfg.dataset_kwargs(**kw))
    validation = TimeSeriesDataSet.from_dataset(training, pdf, predict=True, stop_randomization=True)
    return training, validation


def fit_encoders(distinct_values: dict) -> dict:
    """Global label encoders from distinct values, so every chunk maps a category to the same id."""

    def enc(values):
        return NaNLabelEncoder().fit(pd.Series([str(v) for v in values]))

    special = {v for c in cfg.SPECIAL_DAYS for v in distinct_values[c]}
    encoders = {c: enc(distinct_values[c]) for c in cfg.GROUP_IDS + ["month"]}
    encoders["special_days"] = enc(special)
    for g in cfg.GROUP_IDS:  # TimeSeriesDataSet's internal group-id encoders
        encoders[f"__group_id__{g}"] = enc(distinct_values[g])
    return encoders


def _pool_standard_scalers(parts: list) -> StandardScaler:
    """Exact full-data StandardScaler from per-chunk fits (pooled mean and population variance)."""
    if not all(isinstance(p, StandardScaler) for p in parts):
        raise TypeError("only StandardScaler scalers can be merged")
    n = np.array([np.asarray(p.n_samples_seen_, dtype=float).max() for p in parts])[:, None]
    means = np.stack([p.mean_ for p in parts])
    variances = np.stack([p.var_ for p in parts])
    mean = (n * means).sum(0) / n.sum()
    var = (n * (variances + (means - mean) ** 2)).sum(0) / n.sum()
    merged = deepcopy(parts[0])
    merged.mean_, merged.var_, merged.n_samples_seen_ = mean, var, int(n.sum())
    # sklearn's own rule for constant features (scale 1), so the result matches StandardScaler.fit
    constant = _is_constant_feature(var, mean, merged.n_samples_seen_)
    merged.scale_ = _handle_zeros_in_scale(np.sqrt(var), copy=False, constant_mask=constant)
    return merged


def fit_parameters(reader: Reader, max_time_idx: int, **kw) -> dict:
    """One pass over the shards that returns the parameters a full-frame TimeSeriesDataSet would fit."""
    encoders = fit_encoders(reader.distinct(cfg.CATEGORICAL_COLUMNS))
    norms, scalers, base = [], {}, None
    for shard in reader.shards:
        params = TimeSeriesDataSet(
            reader.read_shard(shard, max_time_idx),
            **cfg.dataset_kwargs(**kw),
            categorical_encoders=encoders,
        ).get_parameters()
        norms.append(params["target_normalizer"].norm_)
        for name, scaler in params["scalers"].items():
            scalers.setdefault(name, []).append(scaler)
        base = base or params
        release_dataset_caches()

    normalizer = deepcopy(base["target_normalizer"])
    normalizer.norm_ = pd.concat(norms)  # one row per series, and each series lives in one shard
    normalizer.missing_ = normalizer.norm_.median().to_dict()
    return {
        **base,
        "target_normalizer": normalizer,
        "scalers": {name: _pool_standard_scalers(parts) for name, parts in scalers.items()},
    }


class ChunkedSeriesDataset(IterableDataset):
    """Streams training (or validation) batches one shard of whole series at a time.

    Each pass visits every shard once, in a new random order for training. The next shard loads on a
    background thread while the current one trains. Every chunk is built with the same fitted
    parameters, so the model sees one consistent stream of batches and needs only one `trainer.fit`.
    """

    def __init__(
        self,
        reader: Reader,
        params: dict,
        max_time_idx: Optional[int] = None,
        predict: bool = False,
        batch_size: int = 128,
        seed: Optional[int] = None,
    ):
        self.reader, self.params, self.max_time_idx = reader, params, max_time_idx
        self.predict, self.batch_size = predict, batch_size
        self._rng = np.random.default_rng(seed)

    def _batches(self, chunk: pd.DataFrame):
        ds = TimeSeriesDataSet.from_parameters(
            self.params, chunk, predict=self.predict, stop_randomization=self.predict
        )
        # drop_last=False: dropping a partial batch per chunk would lose up to batch_size-1 samples per shard
        return ds.to_dataloader(train=not self.predict, batch_size=self.batch_size, num_workers=0, drop_last=False)

    def __iter__(self):
        order = list(self.reader.shards) if self.predict else list(self._rng.permutation(self.reader.shards))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.reader.read_shard, order[0], self.max_time_idx)
            for i in range(len(order)):
                chunk = pending.result()
                if i + 1 < len(order):
                    pending = pool.submit(self.reader.read_shard, order[i + 1], self.max_time_idx)
                yield from self._batches(chunk)
                del chunk
                release_dataset_caches()

    def to_dataloader(self) -> DataLoader:
        # Batches come pre-collated, and the Spark session lives in this process, so: no workers, no batching.
        return DataLoader(self, batch_size=None, num_workers=0)


def predict_chunked(model, reader: Reader, params: dict, batch_size: int = 1280, **predict_kwargs):
    """`model.predict` on the validation windows, one shard at a time.

    pytorch-forecasting's predict only accepts a TimeSeriesDataSet-backed DataLoader, so evaluation builds each
    shard's predict dataset (the last window per series), predicts it, and concatenates. Returns (output, target).
    """
    import torch

    outputs, targets = [], []
    for shard in reader.shards:
        ds = TimeSeriesDataSet.from_parameters(params, reader.read_shard(shard), predict=True, stop_randomization=True)
        # predict() adds its callback to trainer_kwargs in place, so each call gets a fresh copy
        kw = {**predict_kwargs, "trainer_kwargs": dict(predict_kwargs.get("trainer_kwargs") or {})}
        pred = model.predict(ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0), return_y=True, **kw)
        outputs.append(pred.output)
        targets.append(pred.y[0])
        del ds
        release_dataset_caches()
    return torch.cat(outputs), torch.cat(targets)
