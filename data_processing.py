import pandas as pd
import numpy as np
from typing import Dict, Tuple
from sklearn.utils.validation import check_is_fitted

def prepare_stock_data(df, mid_price_type='HL', scaler=None):
    """
    Prepare bar-price proxy returns without fitting on future observations.

    By default ``pct_change_norm`` is a backwards-compatible alias for raw
    percentage returns. An optional scaler must already have been fitted on
    a separate historical training window; this function only transforms.
    HL/OC are OHLC bar proxies, not bid/ask quote midpoints.

    Parameters:
    -----------
    df : pd.DataFrame
        Stock data with OHLC prices
    mid_price_type : str
        'HL' for (High+Low)/2 or 'OC' for (Open+Close)/2
    """
    df = df.copy()

    # Calculate mid-price
    if mid_price_type not in {'HL', 'OC'}:
        raise ValueError("mid_price_type must be 'HL' or 'OC'")
    if mid_price_type == 'HL':
        df['mid_price'] = (df['High'] + df['Low']) / 2
    else:  # 'OC'
        df['mid_price'] = (df['Open'] + df['Close']) / 2

    # Calculate percentage change
    df['pct_change'] = df['mid_price'].pct_change(fill_method=None)

    # Remove NaN
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['pct_change'])

    if scaler is None:
        df['pct_change_norm'] = df['pct_change']
    else:
        check_is_fitted(scaler)
        df['pct_change_norm'] = scaler.transform(df[['pct_change']]).reshape(-1)

    return df


def create_stream(data, embedding_dim=5):
    """
    Create streaming data with autoregressive features

    Parameters:
    -----------
    data : pd.DataFrame
        Prepared data with 'pct_change_norm' column
    embedding_dim : int
        Number of lag features

    Yields:
    -------
    x : dict
        Features as dictionary
    y : float
        Target value
    """
    values = data['pct_change_norm'].values

    for i in range(embedding_dim, len(values)):
        # Features: past embedding_dim values
        x = {f'lag_{j}': values[i-j-1] for j in range(embedding_dim)}
        # Target: current value
        y = values[i]
        yield x, y
