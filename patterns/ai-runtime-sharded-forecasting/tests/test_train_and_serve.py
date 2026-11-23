"""Smoke test of the shared path: chunked stream → one trainer.fit → pyfunc save/load → predict."""

import pickle
import sys
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import mlflow
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import loaders  # noqa: E402
import tft_config as cfg  # noqa: E402
from forecaster import QUANTILE_COLUMNS, TFTForecaster  # noqa: E402
from test_loaders import ENC, PRED, cutoff, frame, reader, chunked_params  # noqa: E402,F401


def test_train_on_stream_then_serve(tmp_path, frame, reader, chunked_params, cutoff):  # noqa: F811
    train = loaders.ChunkedSeriesDataset(reader, chunked_params, max_time_idx=cutoff, batch_size=16, seed=0)
    val = loaders.ChunkedSeriesDataset(reader, chunked_params, predict=True, batch_size=16)
    template = TimeSeriesDataSet.from_parameters(chunked_params, reader.read_shard(reader.shards[0], cutoff))
    model = TemporalFusionTransformer.from_dataset(template, **cfg.tft_kwargs())

    # same callbacks as 01_train_and_log (LearningRateMonitor needs a logger; the notebook uses MLFlowLogger)
    checkpoint = ModelCheckpoint(monitor="val_loss", mode="min")
    trainer = pl.Trainer(
        max_epochs=2, accelerator="cpu", gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=10, mode="min"), LearningRateMonitor(), checkpoint],
        logger=CSVLogger(tmp_path), enable_progress_bar=False, default_root_dir=tmp_path,
    )
    trainer.fit(model, train_dataloaders=train.to_dataloader(), val_dataloaders=val.to_dataloader())
    assert trainer.global_step > 0

    ckpt = checkpoint.best_model_path
    params_path = tmp_path / "dataset_params.pkl"
    params_path.write_bytes(pickle.dumps(chunked_params))

    request = frame.groupby(cfg.GROUP_IDS).tail(ENC + PRED)[cfg.COLUMNS].reset_index(drop=True)
    mlflow.pyfunc.save_model(
        tmp_path / "pyfunc",
        python_model=TFTForecaster(),
        artifacts={"checkpoint": str(ckpt), "dataset_params": str(params_path)},
        code_paths=[str(ROOT / f) for f in ("forecaster.py", "loaders.py", "tft_config.py")],
    )
    out = mlflow.pyfunc.load_model(str(tmp_path / "pyfunc")).predict(request)

    num_series = frame.groupby(cfg.GROUP_IDS).ngroups
    assert len(out) == num_series * PRED
    assert list(out.columns) == cfg.GROUP_IDS + ["time_idx"] + QUANTILE_COLUMNS
    assert out[QUANTILE_COLUMNS].notna().all().all()  # an untrained model's quantiles may still cross
    assert set(out.time_idx) == set(range(int(frame.time_idx.max()) - PRED + 1, int(frame.time_idx.max()) + 1))


def test_predict_chunked_matches_full_frame_metrics(frame, reader, chunked_params):  # noqa: F811
    """model.predict needs a TimeSeriesDataSet loader, so chunked evaluation predicts shard by shard."""
    from pytorch_forecasting import Baseline
    from pytorch_forecasting.metrics import MAE

    full_val = TimeSeriesDataSet.from_parameters(
        chunked_params, loaders.prepare(frame[cfg.COLUMNS].copy()), predict=True, stop_randomization=True
    )
    model = TemporalFusionTransformer.from_dataset(full_val, **cfg.tft_kwargs()).eval()
    def kw():  # fresh each call: predict() mutates trainer_kwargs
        return dict(trainer_kwargs=dict(accelerator="cpu", logger=False, enable_progress_bar=False))

    for m in (Baseline(), model):
        full = m.predict(full_val.to_dataloader(train=False, batch_size=64), return_y=True, **kw())
        output, y = loaders.predict_chunked(m, reader, chunked_params, batch_size=64, **kw())
        assert output.shape == full.output.shape
        torch.testing.assert_close(MAE()(output, y), MAE()(full.output, full.y))
