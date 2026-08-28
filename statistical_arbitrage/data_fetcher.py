import yfinance as yf
import pandas as pd

def get_historical_prices(ticker_1, ticker_2, start_date, end_date):
    """
    Fetches adjusted closing prices for two assets.
    """
    print(f"Fetching data for {ticker_1} and {ticker_2}...")
    data = yf.download([ticker_1, ticker_2], start=start_date, end=end_date)['Adj Close']
    
    # Drop any missing values to ensure clean time-series data
    data = data.dropna()
    
    return data