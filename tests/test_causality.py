import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler
from sklearn.exceptions import NotFittedError
from data_processing import prepare_stock_data, create_stream


def prices(values):
    return pd.DataFrame({k: values for k in ['High', 'Low', 'Open', 'Close']})


def test_future_prices_cannot_change_past_features():
    prefix = prices([100., 102., 101., 104., 103.])
    extended = pd.concat([prefix, prices([1., 100000.])], ignore_index=True)
    pd.testing.assert_frame_equal(prepare_stock_data(prefix), prepare_stock_data(extended).loc[1:4])


def test_scaler_must_be_fitted_and_is_not_refitted():
    with pytest.raises(NotFittedError):
        prepare_stock_data(prices([100, 101, 99]), scaler=MinMaxScaler())
    scaler = MinMaxScaler().fit(pd.DataFrame({'pct_change': [-.01, .01]}))
    before = scaler.data_max_.copy()
    result = prepare_stock_data(prices([100, 101, 200]), scaler=scaler)
    np.testing.assert_array_equal(before, scaler.data_max_)
    assert result.pct_change_norm.iloc[-1] > 1


def test_stream_uses_only_past_targets():
    data = prepare_stock_data(prices([100, 102, 101, 104, 103]))
    x, y = next(create_stream(data, embedding_dim=2))
    assert x == {'lag_0': data.pct_change_norm.iloc[1], 'lag_1': data.pct_change_norm.iloc[0]}
    assert y == data.pct_change_norm.iloc[2]
