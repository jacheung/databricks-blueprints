"""Parity tests: the chunked loader must produce exactly what one full-frame TimeSeriesDataSet produces.

Spark is replaced by pandas-backed reader callables, so this runs locally on CPU:
    pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pytorch_forecasting import TimeSeriesDataSet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import loaders  # noqa: E402
import tft_config as cfg  # noqa: E402

NUM_SHARDS = 3
ENC, PRED = 8, 3  # short windows keep the test fast


def make_frame(num_agencies=4, num_skus=3, num_months=20, seed=0) -> pd.DataFrame:
    """Tiny stallion-shaped frame: the same columns, with random values."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(num_agencies):
        for s in range(num_skus):
            base = rng.uniform(50, 500)
            for t in range(num_months):
                month = t % 12 + 1
                row = dict(
                    agency=f"Agency_{a:02d}",
                    sku=f"SKU_{s:02d}",
                    time_idx=t,
                    month=str(month),
                    volume=float(base * (1 + 0.3 * np.sin(month)) + rng.normal(0, 5)),
                    industry_volume=float(rng.uniform(4e8, 6e8)),
                    soda_volume=float(rng.uniform(5e7, 7e7)),
                    avg_max_temp=float(20 + 8 * np.sin(month) + rng.normal()),
                    price_regular=float(rng.uniform(1000, 2000)),
                    discount_in_percent=float(rng.uniform(0, 20)),
                    avg_population_2017=float(1e5 * (a + 1)),
                    avg_yearly_household_income_2017=float(1e5 + 1e4 * a),
                )
                for i, day in enumerate(cfg.SPECIAL_DAYS):
                    row[day] = day if (month + i) % 7 == 0 else "-"
                rows.append(row)
    df = pd.DataFrame(rows)
    df["volume"] = df["volume"].clip(lower=0.1)
    df["log_volume"] = np.log(df.volume + 1e-8)
    df["avg_volume_by_sku"] = df.groupby(["time_idx", "sku"]).volume.transform("mean")
    df["avg_volume_by_agency"] = df.groupby(["time_idx", "agency"]).volume.transform("mean")
    codes = df.groupby(cfg.GROUP_IDS, sort=True).ngroup()
    df["shard"] = codes % NUM_SHARDS
    return df


@pytest.fixture(scope="module")
def frame():
    return make_frame()


@pytest.fixture(scope="module")
def cutoff(frame):
    return int(frame.time_idx.max()) - PRED


@pytest.fixture(scope="module")
def reader(frame):
    """Pandas stand-in for the Spark reader: same signatures, same filtering semantics."""

    def read_shard(shard, max_time_idx=None):
        out = frame[frame["shard"] == shard]
        if max_time_idx is not None:
            out = out[out.time_idx <= max_time_idx]
        return loaders.prepare(out[cfg.COLUMNS].copy())

    def distinct(columns):
        return {c: frame[c].unique().tolist() for c in columns}

    return loaders.Reader(read_shard=read_shard, distinct=distinct, shards=list(range(NUM_SHARDS)))


@pytest.fixture(scope="module")
def full_training(frame, cutoff):
    data = loaders.prepare(frame[frame.time_idx <= cutoff][cfg.COLUMNS].copy())
    return TimeSeriesDataSet(data, **cfg.dataset_kwargs(ENC, PRED))


@pytest.fixture(scope="module")
def chunked_params(reader, cutoff):
    return loaders.fit_parameters(reader, cutoff, **{"max_encoder_length": ENC, "max_prediction_length": PRED})


def _items_by_key(ds: TimeSeriesDataSet) -> dict:
    keys = ds.decoded_index[cfg.GROUP_IDS + ["time_idx_first", "time_idx_last"]].itertuples(index=False)
    return {tuple(k): i for i, k in enumerate(keys)}


def _assert_same_item(a, b):
    (xa, (ya, _)), (xb, (yb, _)) = a, b
    assert xa.keys() == xb.keys()
    for name in xa:
        va, vb = xa[name], xb[name]
        if isinstance(va, torch.Tensor):
            torch.testing.assert_close(va, vb, msg=name)
        else:
            np.testing.assert_array_equal(va, vb, err_msg=name)
    torch.testing.assert_close(ya, yb)


def test_merged_normalizer_matches_full_frame(full_training, chunked_params):
    full = full_training.target_normalizer
    merged = chunked_params["target_normalizer"]
    pd.testing.assert_frame_equal(merged.norm_.sort_index(), full.norm_.sort_index())
    assert merged.missing_ == pytest.approx(full.missing_)


def test_merged_scalers_match_full_frame(full_training, chunked_params):
    full = full_training.get_parameters()["scalers"]
    merged = chunked_params["scalers"]
    assert merged.keys() == full.keys()
    for name in full:
        np.testing.assert_allclose(merged[name].mean_, full[name].mean_, rtol=1e-10, err_msg=name)
        np.testing.assert_allclose(merged[name].scale_, full[name].scale_, rtol=1e-10, err_msg=name)


def test_chunk_samples_equal_full_frame_samples(full_training, chunked_params, reader, cutoff):
    full_items = _items_by_key(full_training)
    seen = 0
    for shard in reader.shards:
        chunk = TimeSeriesDataSet.from_parameters(chunked_params, reader.read_shard(shard, cutoff))
        for key, i in _items_by_key(chunk).items():
            _assert_same_item(chunk[i], full_training[full_items[key]])
            seen += 1
    assert seen == len(full_training)  # every full-frame sample appears in exactly one chunk


def test_chunked_dataset_streams_every_sample_once_per_epoch(full_training, chunked_params, reader, cutoff):
    ds = loaders.ChunkedSeriesDataset(reader, chunked_params, max_time_idx=cutoff, batch_size=16, seed=0)
    epoch_1 = [x["groups"].shape[0] for x, _ in ds]
    epoch_2_first_groups = next(iter(ds))[0]["groups"]
    assert sum(epoch_1) == len(full_training)
    assert len(epoch_1) > NUM_SHARDS  # several batches per shard
    assert epoch_2_first_groups is not None  # re-iterable for the next epoch


def test_chunked_validation_matches_full_frame(frame, full_training, chunked_params, reader):
    full_val = TimeSeriesDataSet.from_dataset(
        full_training, loaders.prepare(frame[cfg.COLUMNS].copy()), predict=True, stop_randomization=True
    )
    ds = loaders.ChunkedSeriesDataset(reader, chunked_params, predict=True, batch_size=4)
    assert sum(x["groups"].shape[0] for x, _ in ds) == len(full_val)


def test_chunk_datasets_are_released(reader, chunked_params, cutoff):
    """TimeSeriesDataSet's class-level lru_cache properties keep every instance alive; chunking must not accumulate them."""
    import gc

    def live():
        gc.collect()
        return sum(type(o) is TimeSeriesDataSet for o in gc.get_objects())  # type(): safe on dead weakproxies

    before = live()
    loaders.fit_parameters(reader, cutoff, max_encoder_length=ENC, max_prediction_length=PRED)
    for _ in loaders.ChunkedSeriesDataset(reader, chunked_params, max_time_idx=cutoff, batch_size=16, seed=0):
        pass
    assert live() <= before + 1  # at most the most recent chunk's dataset
