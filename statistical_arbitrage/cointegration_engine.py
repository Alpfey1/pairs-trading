import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

def calculate_hedge_ratio(asset_y, asset_x):
    """
    Runs a linear regression (OLS) to find the hedge ratio.
    We are finding how many units of X we need to short for every 1 unit of Y we buy.
    """
    X = sm.add_constant(asset_x)
    model = sm.OLS(asset_y, X).fit()
    return model.params[asset_x.name]

def calculate_spread(asset_y, asset_x, hedge_ratio):
    """
    Calculates the spread: Y - (Hedge_Ratio * X)
    """
    return asset_y - (hedge_ratio * asset_x)

def test_cointegration(spread):
    """
    Runs the Augmented Dickey-Fuller test.
    Returns True if p-value < 0.05 (meaning the spread is stationary/mean-reverting).
    """
    adf_result = adfuller(spread)
    p_value = adf_result[1]
    return p_value < 0.05, p_value

def generate_signals(spread, window=20):
    """
    Calculates the Z-Score of the spread and generates trading signals.
    """
    spread_mean = spread.rolling(window=window).mean()
    spread_std = spread.rolling(window=window).std()
    
    z_score = (spread - spread_mean) / spread_std
    
    signals = pd.DataFrame(index=spread.index)
    signals['spread'] = spread
    signals['z_score'] = z_score
    signals['signal'] = 0
    
    # Entry and Exit logic
    signals.loc[z_score > 2.0, 'signal'] = -1  # Short the spread
    signals.loc[z_score < -2.0, 'signal'] = 1  # Long the spread
    signals.loc[abs(z_score) < 0.5, 'signal'] = 0 # Exit trade
    
    return signals