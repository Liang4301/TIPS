DAILY_NORM_FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trend_5",
    "trend_10",
    "trend_20",
    "daily_norm_open",
    "daily_norm_high",
    "daily_norm_low",
    "daily_norm_close",
    "daily_norm_volume",
]
FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trend_5",
    "trend_10",
    "trend_20",
]
FEATURES_6MA = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trend_5",
    "trend_10",
    "trend_15",
    "trend_20",
    "trend_25",
    "trend_30",
]
OHLCV_DAILY_NORM = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "daily_norm_open",
    "daily_norm_high",
    "daily_norm_low",
    "daily_norm_close",
    "daily_norm_volume",
]
OHLCV = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]
DAILY_NORM = [
    "daily_norm_open",
    "daily_norm_high",
    "daily_norm_low",
    "daily_norm_close",
    "daily_norm_volume",
]
DAILY_NORM_3MA = [
    "daily_norm_open",
    "daily_norm_high",
    "daily_norm_low",
    "daily_norm_close",
    "daily_norm_volume",
    "trend_5",
    "trend_10",
    "trend_20",
]
TARGET = "cumret_5"


AVAILTASKS = {
    "short_term": {"future": 5, "seq_len": 20, "batch_size": 64},
    "mid_term": {"future": 10, "seq_len": 40, "batch_size": 32},
    "long_term": {"future": 20, "seq_len": 60, "batch_size": 16},
}


DATA_SPLIT = {
    "full": {
        "train_start": "2008-01-04",
        "val_start": "2020-01-01",
        "test_start": "2021-01-01",
        "test_end": "2024-12-30",
    },
    "split_0": {
        "train_start": 2008,
        "val_start": 2011,
        "test_start": 2012,
        "test_end": 2015,
    },
    "split_1": {
        "train_start": 2008,
        "val_start": 2012,
        "test_start": 2013,
        "test_end": 2016,
    },
    "split_2": {
        "train_start": 2008,
        "val_start": 2013,
        "test_start": 2014,
        "test_end": 2017,
    },
    "split_3": {
        "train_start": 2008,
        "val_start": 2014,
        "test_start": 2015,
        "test_end": 2018,
    },
    "split_4": {
        "train_start": 2008,
        "val_start": 2015,
        "test_start": 2016,
        "test_end": 2019,
    },
    "split_5": {
        "train_start": 2008,
        "val_start": 2016,
        "test_start": 2017,
        "test_end": 2020,
    },
    "split_6": {
        "train_start": 2008,
        "val_start": 2017,
        "test_start": 2018,
        "test_end": 2021,
    },
    "split_7": {
        "train_start": 2008,
        "val_start": 2018,
        "test_start": 2019,
        "test_end": 2022,
    },
    "split_8": {
        "train_start": 2008,
        "val_start": 2019,
        "test_start": 2020,
        "test_end": 2023,
    },
}
