# ₿ Bitcoin Price Prediction

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006400?style=for-the-badge)

An AI-powered Bitcoin price direction prediction application built with **Streamlit**, **scikit-learn**, and **XGBoost**. The app fetches live data from **Yahoo Finance**, computes technical indicators, and predicts whether Bitcoin's price will go up or down.

---

## ✨ Features

- **Live Data**: Fetches real-time Bitcoin (BTC-USD) data from Yahoo Finance
- **Multiple ML Models**: Choose between Random Forest and XGBoost classifiers
- **Technical Indicators**: SMA, EMA, RSI, MACD, Bollinger Bands, Volatility
- **Walk-Forward Backtesting**: Robust validation with proper train/test splits
- **Interactive Charts**: Candlestick charts, prediction overlays, RSI, and more (Plotly)
- **Performance Dashboard**: Accuracy, Precision, F1 Score gauges + confusion matrix
- **Pleasant Dark UI**: Crypto-themed gradient background with modern styling
- **Configurable**: Adjust model type, data period, prediction horizon, and chart display

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Dhanalakshmi199/Bitcoin-price-prediction.git
   cd Bitcoin-price-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**
   - The app will automatically open at `http://localhost:8501`

---

## 📁 Project Structure

```
Bitcoin-price-prediction/
├── app.py                  # Main Streamlit web application
├── model.py                # ML model training, backtesting & prediction
├── data_fetcher.py         # Yahoo Finance data fetching + feature engineering
├── utils.py                # Plotting utilities (Plotly charts)
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
├── README.md               # This file
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
└── assets/
    └── style.css           # Custom CSS styles
```

---

## 🔧 How It Works

### Data Pipeline
1. **Fetch**: Downloads historical BTC-USD data from Yahoo Finance using `yfinance`
2. **Feature Engineering**: Computes 25+ technical indicators:
   - Simple Moving Averages (7, 14, 30, 90, 200 days)
   - Exponential Moving Averages (12, 26, 50 days)
   - RSI (Relative Strength Index)
   - MACD (Moving Average Convergence Divergence)
   - Bollinger Bands (Upper, Middle, Lower, Width)
   - Rolling Volatility (7, 14, 30 days)
   - Price Ratios and Lagged Returns
3. **Target Creation**: Binary classification — will price go UP (1) or DOWN (0)?

### Machine Learning Models
- **Random Forest Classifier**: Ensemble of 200 decision trees
- **XGBoost Classifier**: Gradient-boosted trees with 200 estimators

### Backtesting
- Walk-forward validation starting from 60% of data
- Steps of 5% of total data for each test window
- Ensures no data leakage from future to past

---

## 📊 Technical Indicators Used

| Indicator | Description |
|-----------|-------------|
| SMA | Simple Moving Average (7, 14, 30, 90, 200 days) |
| EMA | Exponential Moving Average (12, 26, 50 days) |
| RSI | Relative Strength Index (14-period) |
| MACD | Moving Average Convergence Divergence |
| Bollinger Bands | Upper, Middle, Lower bands + Width |
| Volatility | Rolling standard deviation of returns |
| Price Ratios | Close/Open, High/Low, Price Range |
| Lagged Returns | 1, 2, 3, 5, 7-day returns |
| Volume Metrics | Volume change, SMA, Volume Ratio |

---

## ⚠️ Disclaimer

This application is for **educational purposes only**. Cryptocurrency markets are highly volatile and unpredictable. The predictions made by this application should **NOT** be used as financial advice. Always do your own research and consult with a financial advisor before making investment decisions.

---

## 🛠️ Technologies

- **[Streamlit](https://streamlit.io/)** — Web application framework
- **[yfinance](https://github.com/ranaroussi/yfinance)** — Yahoo Finance data API
- **[scikit-learn](https://scikit-learn.org/)** — Machine learning library
- **[XGBoost](https://xgboost.readthedocs.io/)** — Gradient boosting library
- **[Plotly](https://plotly.com/python/)** — Interactive charting library
- **[Pandas](https://pandas.pydata.org/)** — Data manipulation
- **[NumPy](https://numpy.org/)** — Numerical computing

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).
