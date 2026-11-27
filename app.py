import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from data_fetcher import prepare_data, get_feature_columns, fetch_bitcoin_data
from model import backtest, calculate_metrics, get_feature_importance, get_latest_prediction
from utils import (
    create_candlestick_chart,
    create_prediction_chart,
    create_feature_importance_chart,
    create_metrics_chart,
    create_confusion_matrix_chart,
    create_rsi_chart
)

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="₿ Bitcoin Price Prediction",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# Custom CSS for Pleasant Dark Background
# ──────────────────────────────────────────────
def load_css():
    css = """
    <style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0f0f2e 25%, #1a1040 50%, #0d1b2a 75%, #0a0a1a 100%);
        background-attachment: fixed;
    }
    
    /* Animated subtle particles effect via pseudo-element */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(circle at 20% 50%, rgba(108, 99, 255, 0.05) 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, rgba(0, 212, 170, 0.05) 0%, transparent 50%),
            radial-gradient(circle at 40% 80%, rgba(247, 201, 72, 0.03) 0%, transparent 50%);
        pointer-events: none;
        z-index: 0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d2b 0%, #1a1040 100%);
        border-right: 1px solid rgba(108, 99, 255, 0.2);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #e0e0e0 !important;
    }
    
    /* Metric containers */
    [data-testid="stMetric"] {
        background: rgba(15, 15, 45, 0.6);
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 12px;
        padding: 15px;
        backdrop-filter: blur(10px);
    }
    
    [data-testid="stMetricValue"] {
        color: #00d4aa !important;
        font-size: 1.8rem !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #b0b0b0 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6c63ff 0%, #5a52d5 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #7d75ff 0%, #6c63ff 100%);
        box-shadow: 0 4px 15px rgba(108, 99, 255, 0.4);
        transform: translateY(-1px);
    }
    
    /* Select boxes and inputs */
    .stSelectbox > div > div,
    .stSlider > div > div {
        color: #e0e0e0;
    }
    
    /* Info/Success/Warning boxes */
    .stAlert {
        background: rgba(15, 15, 45, 0.6);
        border-radius: 8px;
    }
    
    /* Dividers */
    hr {
        border-color: rgba(108, 99, 255, 0.2);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(15, 15, 45, 0.6);
        border-radius: 8px 8px 0 0;
        border: 1px solid rgba(108, 99, 255, 0.2);
        color: #b0b0b0;
    }
    
    .stTabs [aria-selected="true"] {
        background: rgba(108, 99, 255, 0.2);
        color: #e0e0e0 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(15, 15, 45, 0.6);
        border-radius: 8px;
        color: #e0e0e0;
    }
    
    /* Custom title styling */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #f7c948, #ff9f43, #f7c948);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0;
        padding-bottom: 0;
    }
    
    .sub-title {
        text-align: center;
        color: #7a7a9e;
        font-size: 1.1rem;
        margin-top: 0;
        padding-top: 5px;
    }
    
    /* Prediction card */
    .prediction-card {
        background: rgba(15, 15, 45, 0.7);
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    
    .prediction-up {
        border-color: rgba(0, 212, 170, 0.5);
        box-shadow: 0 0 20px rgba(0, 212, 170, 0.15);
    }
    
    .prediction-down {
        border-color: rgba(255, 107, 107, 0.5);
        box-shadow: 0 0 20px rgba(255, 107, 107, 0.15);
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


load_css()

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown('<h1 class="main-title">₿ Bitcoin Price Prediction</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">AI-powered price direction prediction using Machine Learning</p>', unsafe_allow_html=True)
st.markdown("---")

# ──────────────────────────────────────────────
# Sidebar Configuration
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    
    model_type = st.selectbox(
        "🤖 ML Model",
        ["Random Forest", "XGBoost"],
        index=1,
        help="Choose the machine learning model for prediction"
    )
    model_key = "random_forest" if model_type == "Random Forest" else "xgboost"
    
    data_period = st.selectbox(
        "📅 Data Period",
        ["1y", "2y", "5y", "max"],
        index=2,
        help="How much historical data to use"
    )
    
    prediction_horizon = st.slider(
        "🔮 Prediction Horizon (days)",
        min_value=1,
        max_value=7,
        value=1,
        help="How many days ahead to predict"
    )
    
    chart_days = st.slider(
        "📊 Chart Display (days)",
        min_value=30,
        max_value=365,
        value=180,
        help="Number of days to show on charts"
    )
    
    st.markdown("---")
    
    run_button = st.button("🚀 Run Prediction", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "This app uses **machine learning** to predict "
        "whether Bitcoin's price will go **up** or **down** "
        "tomorrow, based on technical indicators computed from "
        "live Yahoo Finance data."
    )
    st.markdown("---")
    st.markdown(
        '<p style="color:#555;text-align:center;font-size:0.8rem;">'
        'Data source: Yahoo Finance<br>'
        'Built with Streamlit + scikit-learn + XGBoost</p>',
        unsafe_allow_html=True
    )

# ──────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────
if run_button or "predictions" in st.session_state:
    
    # Run prediction pipeline
    if run_button or "data" not in st.session_state:
        with st.spinner("📡 Fetching live Bitcoin data from Yahoo Finance..."):
            try:
                data = prepare_data(period=data_period, horizon=prediction_horizon)
                st.session_state["data"] = data
                st.session_state["raw_data"] = fetch_bitcoin_data(period=data_period)
            except Exception as e:
                st.error(f"❌ Error fetching data: {str(e)}")
                st.stop()
        
        feature_cols = get_feature_columns(data)
        st.session_state["feature_cols"] = feature_cols
        
        with st.spinner(f"🧠 Training {model_type} model with backtesting..."):
            try:
                predictions, trained_model = backtest(
                    data, feature_cols, model_type=model_key
                )
                st.session_state["predictions"] = predictions
                st.session_state["trained_model"] = trained_model
                
                # Get latest prediction
                pred, conf, _ = get_latest_prediction(
                    data, feature_cols, model_type=model_key
                )
                st.session_state["latest_pred"] = pred
                st.session_state["latest_conf"] = conf
                
                # Metrics
                metrics = calculate_metrics(predictions)
                st.session_state["metrics"] = metrics
                
                # Feature importance
                fi_df = get_feature_importance(trained_model, feature_cols)
                st.session_state["fi_df"] = fi_df
            except Exception as e:
                st.error(f"❌ Error training model: {str(e)}")
                st.stop()
    
    # Retrieve from session state
    data = st.session_state["data"]
    raw_data = st.session_state["raw_data"]
    predictions = st.session_state["predictions"]
    metrics = st.session_state["metrics"]
    fi_df = st.session_state["fi_df"]
    feature_cols = st.session_state["feature_cols"]
    latest_pred = st.session_state.get("latest_pred")
    latest_conf = st.session_state.get("latest_conf")
    
    # ── Latest Price & Prediction ──
    col1, col2, col3, col4 = st.columns(4)
    
    current_price = raw_data["Close"].iloc[-1]
    price_change = raw_data["Close"].iloc[-1] - raw_data["Close"].iloc[-2]
    price_change_pct = (price_change / raw_data["Close"].iloc[-2]) * 100
    
    with col1:
        st.metric(
            "💰 Current Price",
            f"${current_price:,.2f}",
            f"{price_change_pct:+.2f}%"
        )
    with col2:
        st.metric(
            "📈 24h High",
            f"${raw_data['High'].iloc[-1]:,.2f}"
        )
    with col3:
        st.metric(
            "📉 24h Low",
            f"${raw_data['Low'].iloc[-1]:,.2f}"
        )
    with col4:
        st.metric(
            "📊 Volume",
            f"${raw_data['Volume'].iloc[-1]:,.0f}"
        )
    
    st.markdown("---")
    
    # ── Prediction Card ──
    if latest_pred is not None:
        direction = "UP 📈" if latest_pred == 1 else "DOWN 📉"
        direction_class = "prediction-up" if latest_pred == 1 else "prediction-down"
        color = "#00d4aa" if latest_pred == 1 else "#ff6b6b"
        confidence_pct = latest_conf * 100 if latest_conf else 50
        
        st.markdown(f"""
        <div class="prediction-card {direction_class}">
            <h2 style="color: #e0e0e0; margin-bottom: 5px;">🔮 Next Day Prediction</h2>
            <h1 style="color: {color}; font-size: 3rem; margin: 10px 0;">{direction}</h1>
            <p style="color: #b0b0b0; font-size: 1.2rem;">Confidence: <strong style="color: {color};">{confidence_pct:.1f}%</strong></p>
            <p style="color: #555; font-size: 0.8rem; margin-top: 15px;">⚠️ This is not financial advice. Use at your own risk.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("")
    
    # ── Tabs for different views ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Price Chart",
        "🎯 Predictions",
        "📈 Performance",
        "🔧 Technical Indicators"
    ])
    
    with tab1:
        st.plotly_chart(
            create_candlestick_chart(raw_data, "Bitcoin (BTC-USD) Price History", chart_days),
            use_container_width=True
        )
    
    with tab2:
        st.plotly_chart(
            create_prediction_chart(predictions, "Backtest: Predicted vs Actual Price Movements"),
            use_container_width=True
        )
        
        # Show recent predictions table
        with st.expander("📋 Recent Predictions (last 20)"):
            recent = predictions.tail(20).copy()
            recent["Direction"] = recent["Predicted"].map({1: "⬆️ Up", 0: "⬇️ Down"})
            recent["Actual Direction"] = recent["Actual"].map({1: "⬆️ Up", 0: "⬇️ Down"})
            recent["Correct"] = (recent["Actual"] == recent["Predicted"]).map({True: "✅", False: "❌"})
            recent["Confidence"] = (recent["Confidence"] * 100).round(1).astype(str) + "%"
            recent["Close"] = recent["Close"].round(2)
            st.dataframe(
                recent[["Date", "Close", "Direction", "Actual Direction", "Correct", "Confidence"]],
                use_container_width=True,
                hide_index=True
            )
    
    with tab3:
        # Metrics gauges
        st.plotly_chart(
            create_metrics_chart(metrics),
            use_container_width=True
        )
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.plotly_chart(
                create_confusion_matrix_chart(predictions),
                use_container_width=True
            )
        
        with col_b:
            st.plotly_chart(
                create_feature_importance_chart(fi_df),
                use_container_width=True
            )
        
        # Detailed metrics
        with st.expander("📊 Detailed Metrics"):
            metrics_df = pd.DataFrame({
                "Metric": list(metrics.keys()),
                "Value": [f"{v:.4f}" if isinstance(v, float) else str(v) for v in metrics.values()]
            })
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    with tab4:
        st.plotly_chart(
            create_rsi_chart(data, chart_days),
            use_container_width=True
        )
        
        # Show available features
        with st.expander("📋 All Features Used"):
            st.write(f"Total features: **{len(feature_cols)}**")
            cols = st.columns(3)
            for i, feat in enumerate(sorted(feature_cols)):
                cols[i % 3].write(f"• {feat}")

else:
    # Landing page when no prediction has been run
    st.markdown("""
    <div style="text-align: center; padding: 60px 20px;">
        <h2 style="color: #7a7a9e;">Welcome to Bitcoin Price Predictor</h2>
        <p style="color: #555; font-size: 1.1rem; max-width: 600px; margin: 20px auto;">
            This application uses machine learning (Random Forest & XGBoost) to predict 
            Bitcoin price direction based on technical indicators computed from live 
            Yahoo Finance data.
        </p>
        <p style="color: #6c63ff; font-size: 1.2rem; margin-top: 30px;">
            👈 Configure settings in the sidebar and click <strong>"🚀 Run Prediction"</strong> to get started!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show a preview chart
    with st.spinner("Loading preview..."):
        try:
            preview_data = fetch_bitcoin_data(period="1y")
            st.plotly_chart(
                create_candlestick_chart(preview_data, "Bitcoin (BTC-USD) — Last 12 Months", 365),
                use_container_width=True
            )
        except Exception:
            st.info("Click '🚀 Run Prediction' in the sidebar to load data and start predicting!")
