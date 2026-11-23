"""MLflow pyfunc wrapper for the TFT. It's the same for both loaders, since both produce the same dataset parameters."""

from __future__ import annotations

import pickle

import mlflow
import pandas as pd

QUANTILE_COLUMNS = ["p02", "p10", "p25", "p50", "p75", "p90", "p98"]  # QuantileLoss defaults


class TFTForecaster(mlflow.pyfunc.PythonModel):
    """Forecasts the next 6 months per (agency, sku).

    Input: long-format rows per series with every column in `tft_config.COLUMNS`. Send the last
    `MAX_ENCODER_LENGTH` months of history, then `MAX_PREDICTION_LENGTH` future months. Future rows need
    the known covariates (prices, discounts, holidays, month). Their unknown columns, such as volume, are
    ignored and can be 0.
    Output: one row per (agency, sku, time_idx) in the horizon, with quantile columns p02…p98.
    """

    def load_context(self, context):
        import torch
        from pytorch_forecasting import TemporalFusionTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = TemporalFusionTransformer.load_from_checkpoint(
            # our own checkpoint, logged alongside this model: it pickles the loss and metrics modules
            context.artifacts["checkpoint"], map_location=device, weights_only=False
        ).eval()
        with open(context.artifacts["dataset_params"], "rb") as f:
            self.params = pickle.load(f)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        from pytorch_forecasting import TimeSeriesDataSet

        import loaders
        import tft_config as cfg

        data = loaders.prepare(model_input[cfg.COLUMNS].copy())
        ds = TimeSeriesDataSet.from_parameters(self.params, data, predict=True, stop_randomization=True)
        pred = self.model.predict(
            ds.to_dataloader(train=False, batch_size=1024, num_workers=0),
            mode="quantiles",
            return_index=True,
            trainer_kwargs=dict(logger=False, enable_progress_bar=False, enable_model_summary=False),
        )
        quantiles = pred.output.cpu().numpy()  # (series, horizon, quantile)
        index = pred.index.reset_index(drop=True)
        horizon = quantiles.shape[1]
        out = index.loc[index.index.repeat(horizon), cfg.GROUP_IDS].reset_index(drop=True)
        out["time_idx"] = (index["time_idx"].to_numpy()[:, None] + range(horizon)).reshape(-1)
        out[QUANTILE_COLUMNS] = quantiles.reshape(-1, quantiles.shape[2])
        return out.astype({c: str for c in cfg.GROUP_IDS})
