import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def create_candlestick_chart(df, title="Bitcoin Price History", last_n_days=None):
    """Create an interactive candlestick chart with volume."""
    if last_n_days and len(df) > last_n_days:
        df = df.tail(last_n_days)
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=("", "Volume")
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="BTC-USD",
            increasing_line_color="#00d4aa",
            decreasing_line_color="#ff6b6b"
        ),
        row=1, col=1
    )
    
    # Volume bars
    colors = ["#00d4aa" if c >= o else "#ff6b6b" 
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=colors,
            opacity=0.5
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="#e0e0e0")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=False,
        font=dict(color="#b0b0b0")
    )
    
    fig.update_xaxes(gridcolor="rgba(100,100,150,0.2)")
    fig.update_yaxes(gridcolor="rgba(100,100,150,0.2)")
    
    return fig


def create_prediction_chart(predictions_df, title="Prediction Results"):
    """Create chart showing predictions vs actual."""
    if predictions_df.empty:
        return go.Figure()
    
    fig = go.Figure()
    
    # Price line
    fig.add_trace(
        go.Scatter(
            x=predictions_df["Date"],
            y=predictions_df["Close"],
            mode="lines",
            name="BTC Price",
            line=dict(color="#6c63ff", width=2)
        )
    )
    
    # Correct predictions
    correct = predictions_df[predictions_df["Actual"] == predictions_df["Predicted"]]
    fig.add_trace(
        go.Scatter(
            x=correct["Date"],
            y=correct["Close"],
            mode="markers",
            name="Correct ✓",
            marker=dict(color="#00d4aa", size=6, symbol="circle")
        )
    )
    
    # Wrong predictions
    wrong = predictions_df[predictions_df["Actual"] != predictions_df["Predicted"]]
    fig.add_trace(
        go.Scatter(
            x=wrong["Date"],
            y=wrong["Close"],
            mode="markers",
            name="Wrong ✗",
            marker=dict(color="#ff6b6b", size=6, symbol="x")
        )
    )
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#e0e0e0")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        height=450,
        font=dict(color="#b0b0b0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    fig.update_xaxes(gridcolor="rgba(100,100,150,0.2)")
    fig.update_yaxes(gridcolor="rgba(100,100,150,0.2)")
    
    return fig


def create_feature_importance_chart(fi_df, title="Top 15 Feature Importance", top_n=15):
    """Create horizontal bar chart for feature importance."""
    if fi_df.empty:
        return go.Figure()
    
    fi_df = fi_df.tail(top_n)
    
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=fi_df["Feature"],
            x=fi_df["Importance"],
            orientation="h",
            marker=dict(
                color=fi_df["Importance"],
                colorscale=[[0, "#6c63ff"], [0.5, "#00d4aa"], [1, "#f7c948"]],
                showscale=False
            )
        )
    )
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#e0e0e0")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        height=450,
        font=dict(color="#b0b0b0"),
        xaxis_title="Importance",
        yaxis_title=""
    )
    
    fig.update_xaxes(gridcolor="rgba(100,100,150,0.2)")
    fig.update_yaxes(gridcolor="rgba(100,100,150,0.2)")
    
    return fig


def create_metrics_chart(metrics):
    """Create a gauge/indicator chart for key metrics."""
    if not metrics:
        return go.Figure()
    
    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]]
    )
    
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=metrics.get("Accuracy", 0) * 100,
            title={"text": "Accuracy", "font": {"size": 16, "color": "#e0e0e0"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#e0e0e0"}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": "#b0b0b0"}},
                "bar": {"color": "#6c63ff"},
                "bgcolor": "rgba(15,15,35,0.8)",
                "borderwidth": 1,
                "bordercolor": "#333",
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,107,107,0.3)"},
                    {"range": [50, 75], "color": "rgba(247,201,72,0.3)"},
                    {"range": [75, 100], "color": "rgba(0,212,170,0.3)"}
                ],
                "threshold": {
                    "line": {"color": "#f7c948", "width": 3},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=metrics.get("Precision", 0) * 100,
            title={"text": "Precision", "font": {"size": 16, "color": "#e0e0e0"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#e0e0e0"}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": "#b0b0b0"}},
                "bar": {"color": "#00d4aa"},
                "bgcolor": "rgba(15,15,35,0.8)",
                "borderwidth": 1,
                "bordercolor": "#333",
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,107,107,0.3)"},
                    {"range": [50, 75], "color": "rgba(247,201,72,0.3)"},
                    {"range": [75, 100], "color": "rgba(0,212,170,0.3)"}
                ],
                "threshold": {
                    "line": {"color": "#f7c948", "width": 3},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=metrics.get("F1 Score", 0) * 100,
            title={"text": "F1 Score", "font": {"size": 16, "color": "#e0e0e0"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#e0e0e0"}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": "#b0b0b0"}},
                "bar": {"color": "#f7c948"},
                "bgcolor": "rgba(15,15,35,0.8)",
                "borderwidth": 1,
                "bordercolor": "#333",
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,107,107,0.3)"},
                    {"range": [50, 75], "color": "rgba(247,201,72,0.3)"},
                    {"range": [75, 100], "color": "rgba(0,212,170,0.3)"}
                ],
                "threshold": {
                    "line": {"color": "#f7c948", "width": 3},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ),
        row=1, col=3
    )
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        height=300,
        font=dict(color="#b0b0b0")
    )
    
    return fig


def create_confusion_matrix_chart(predictions_df):
    """Create a confusion matrix heatmap."""
    if predictions_df.empty:
        return go.Figure()
    
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(predictions_df["Actual"], predictions_df["Predicted"])
    labels = ["Down (0)", "Up (1)"]
    
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, "#1a1a2e"], [0.5, "#6c63ff"], [1, "#00d4aa"]],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 20, "color": "white"},
            showscale=False
        )
    )
    
    fig.update_layout(
        title=dict(text="Confusion Matrix", font=dict(size=18, color="#e0e0e0")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        height=350,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        font=dict(color="#b0b0b0")
    )
    
    return fig


def create_rsi_chart(df, last_n_days=None):
    """Create RSI chart with overbought/oversold zones."""
    if last_n_days and len(df) > last_n_days:
        df = df.tail(last_n_days)
    
    if "RSI" not in df.columns:
        return go.Figure()
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["RSI"],
            mode="lines",
            name="RSI",
            line=dict(color="#6c63ff", width=2)
        )
    )
    
    # Overbought/Oversold lines
    fig.add_hline(y=70, line_dash="dash", line_color="#ff6b6b", 
                  annotation_text="Overbought (70)")
    fig.add_hline(y=30, line_dash="dash", line_color="#00d4aa",
                  annotation_text="Oversold (30)")
    fig.add_hline(y=50, line_dash="dot", line_color="#555")
    
    fig.update_layout(
        title=dict(text="RSI (Relative Strength Index)", font=dict(size=18, color="#e0e0e0")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,35,0.8)",
        height=300,
        yaxis=dict(range=[0, 100]),
        font=dict(color="#b0b0b0"),
        showlegend=False
    )
    
    fig.update_xaxes(gridcolor="rgba(100,100,150,0.2)")
    fig.update_yaxes(gridcolor="rgba(100,100,150,0.2)")
    
    return fig
