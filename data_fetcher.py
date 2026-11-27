import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def fetch_bitcoin_data(period="max"):
    """Fetch Bitcoin price data from Yahoo Finance."""
    ticker = yf.Ticker("BTC-USD")
    df = ticker.history(period=period)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna()
    return df


def calculate_sma(df, column="Close", windows=[7, 14, 30, 90, 200]):
    """Calculate Simple Moving Averages."""
    for window in windows:
        df[f"SMA_{window}"] = df[column].rolling(window=window).mean()
    return df


def calculate_ema(df, column="Close", windows=[12, 26, 50]):
    """Calculate Exponential Moving Averages."""
    for window in windows:
        df[f"EMA_{window}"] = df[column].ewm(span=window, adjust=False).mean()
    return df


def calculate_rsi(df, column="Close", period=14):
    """Calculate Relative Strength Index."""
    delta = df[column].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def calculate_macd(df, column="Close"):
    """Calculate MACD (Moving Average Convergence Divergence)."""
    ema_12 = df[column].ewm(span=12, adjust=False).mean()
    ema_26 = df[column].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def calculate_bollinger_bands(df, column="Close", window=20, num_std=2):
    """Calculate Bollinger Bands."""
    sma = df[column].rolling(window=window).mean()
    std = df[column].rolling(window=window).std()
    df["BB_Upper"] = sma + (std * num_std)
    df["BB_Middle"] = sma
    df["BB_Lower"] = sma - (std * num_std)
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
    return df


def calculate_volatility(df, column="Close", windows=[7, 14, 30]):
    """Calculate rolling volatility (standard deviation of returns)."""
    returns = df[column].pct_change()
    for window in windows:
        df[f"Volatility_{window}"] = returns.rolling(window=window).std()
    return df


def calculate_price_ratios(df):
    """Calculate various price ratios and changes."""
    df["Daily_Return"] = df["Close"].pct_change()
    df["Close_Open_Ratio"] = df["Close"] / df["Open"]
    df["High_Low_Ratio"] = df["High"] / df["Low"]
    df["Price_Range"] = df["High"] - df["Low"]
    df["Price_Range_Pct"] = df["Price_Range"] / df["Close"]
    
    # Lagged returns
    for lag in [1, 2, 3, 5, 7]:
        df[f"Return_Lag_{lag}"] = df["Close"].pct_change(lag)
    
    # Volume changes
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Volume_SMA_7"] = df["Volume"].rolling(window=7).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_7"]
    
    return df


def create_target(df, horizon=1):
    """Create target variable: 1 if price goes up in 'horizon' days, 0 otherwise."""
    df["Target"] = (df["Close"].shift(-horizon) > df["Close"]).astype(int)
    return df


def prepare_data(period="max", horizon=1):
    """Complete data preparation pipeline."""
    # Fetch data
    df = fetch_bitcoin_data(period=period)
    
    # Feature engineering
    df = calculate_sma(df)
    df = calculate_ema(df)
    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = calculate_bollinger_bands(df)
    df = calculate_volatility(df)
    df = calculate_price_ratios(df)
    
    # Create target
    df = create_target(df, horizon=horizon)
    
    # Drop rows with NaN values
    df = df.dropna()
    
    return df


def get_feature_columns(df):
    """Get list of feature columns (excluding OHLCV and target)."""
    exclude_cols = ["Open", "High", "Low", "Close", "Volume", "Dividends", 
                    "Stock Splits", "Target", "Capital Gains"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols
