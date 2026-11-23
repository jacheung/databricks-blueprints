"""Feature and model settings from the pytorch-forecasting stallion tutorial (v1.4.0), defined once.

Both loaders (in-memory and chunked), the training notebook and the serving wrapper read from here.
"""

from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

MAX_PREDICTION_LENGTH = 6
MAX_ENCODER_LENGTH = 24

GROUP_IDS = ["agency", "sku"]
SPECIAL_DAYS = [
    "easter_day",
    "good_friday",
    "new_year",
    "christmas",
    "labor_day",
    "independence_day",
    "revolution_day_memorial",
    "regional_games",
    "fifa_u_17_world_cup",
    "football_gold_cup",
    "beer_capital",
    "music_fest",
]
# String columns that TimeSeriesDataSet label-encodes. `special_days` is a variable group over SPECIAL_DAYS.
CATEGORICAL_COLUMNS = GROUP_IDS + ["month"] + SPECIAL_DAYS
STATIC_REALS = ["avg_population_2017", "avg_yearly_household_income_2017"]
KNOWN_REALS = ["time_idx", "price_regular", "discount_in_percent"]
UNKNOWN_REALS = [
    "volume",
    "log_volume",
    "industry_volume",
    "soda_volume",
    "avg_max_temp",
    "avg_volume_by_agency",
    "avg_volume_by_sku",
]
# Every column a TimeSeriesDataSet needs, so readers can push the projection down to Spark.
COLUMNS = list(dict.fromkeys(CATEGORICAL_COLUMNS + STATIC_REALS + KNOWN_REALS + UNKNOWN_REALS))


def dataset_kwargs(
    max_encoder_length: int = MAX_ENCODER_LENGTH,
    max_prediction_length: int = MAX_PREDICTION_LENGTH,
) -> dict:
    """TimeSeriesDataSet arguments from the tutorial. A function, because the normalizer is stateful."""
    return dict(
        time_idx="time_idx",
        target="volume",
        group_ids=GROUP_IDS,
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=GROUP_IDS,
        static_reals=STATIC_REALS,
        time_varying_known_categoricals=["special_days", "month"],
        variable_groups={"special_days": SPECIAL_DAYS},
        time_varying_known_reals=KNOWN_REALS,
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=UNKNOWN_REALS,
        target_normalizer=GroupNormalizer(groups=GROUP_IDS, transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )


def tft_kwargs() -> dict:
    """TemporalFusionTransformer.from_dataset arguments from the tutorial."""
    return dict(
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=8,
        loss=QuantileLoss(),
        optimizer="ranger",
        reduce_on_plateau_patience=4,
        log_interval=10,
    )
