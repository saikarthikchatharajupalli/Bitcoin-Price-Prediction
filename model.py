import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, accuracy_score, f1_score,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier


def get_model(model_type="random_forest", **kwargs):
    """Get ML model instance based on type."""
    if model_type == "random_forest":
        default_params = {
            "n_estimators": 200,
            "min_samples_split": 50,
            "random_state": 42,
            "n_jobs": -1
        }
        default_params.update(kwargs)
        return RandomForestClassifier(**default_params)
    elif model_type == "xgboost":
        default_params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
            "use_label_encoder": False,
            "eval_metric": "logloss"
        }
        default_params.update(kwargs)
        return XGBClassifier(**default_params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def backtest(df, feature_cols, model_type="random_forest", start_pct=0.6, step_pct=0.05):
    """Walk-forward backtesting.
    
    Args:
        df: DataFrame with features and Target column
        feature_cols: List of feature column names
        model_type: 'random_forest' or 'xgboost'
        start_pct: Fraction of data to use for initial training
        step_pct: Fraction of data for each test step
    
    Returns:
        all_predictions: DataFrame with predictions and actual values
        model: Last trained model (for feature importance)
    """
    total_rows = len(df)
    start_idx = int(total_rows * start_pct)
    step_size = max(int(total_rows * step_pct), 1)
    
    all_predictions = []
    model = None
    
    for i in range(start_idx, total_rows, step_size):
        train = df.iloc[:i]
        test_end = min(i + step_size, total_rows)
        test = df.iloc[i:test_end]
        
        if len(test) == 0:
            break
        
        model = get_model(model_type)
        X_train = train[feature_cols]
        y_train = train["Target"]
        X_test = test[feature_cols]
        y_test = test["Target"]
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)
            if probabilities.shape[1] == 2:
                confidence = probabilities[:, 1]
            else:
                confidence = np.max(probabilities, axis=1)
        else:
            confidence = np.ones(len(predictions)) * 0.5
        
        result = pd.DataFrame({
            "Date": test.index,
            "Actual": y_test.values,
            "Predicted": predictions,
            "Confidence": confidence,
            "Close": test["Close"].values
        })
        all_predictions.append(result)
    
    if all_predictions:
        all_predictions = pd.concat(all_predictions, ignore_index=True)
    else:
        all_predictions = pd.DataFrame(columns=["Date", "Actual", "Predicted", "Confidence", "Close"])
    
    return all_predictions, model


def calculate_metrics(predictions_df):
    """Calculate performance metrics from predictions DataFrame."""
    if predictions_df.empty:
        return {}
    
    actual = predictions_df["Actual"]
    predicted = predictions_df["Predicted"]
    
    metrics = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "F1 Score": f1_score(actual, predicted, zero_division=0),
        "Total Predictions": len(predictions_df),
        "Correct Predictions": (actual == predicted).sum(),
        "Predicted Up": (predicted == 1).sum(),
        "Predicted Down": (predicted == 0).sum(),
        "Actual Up": (actual == 1).sum(),
        "Actual Down": (actual == 0).sum(),
    }
    
    return metrics


def get_feature_importance(model, feature_cols):
    """Extract feature importance from trained model."""
    if model is None:
        return pd.DataFrame()
    
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        return pd.DataFrame()
    
    fi_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importance
    }).sort_values("Importance", ascending=True)
    
    return fi_df


def get_latest_prediction(df, feature_cols, model_type="random_forest"):
    """Train on all data except last row and predict the last row."""
    if len(df) < 100:
        return None, None, None
    
    train = df.iloc[:-1]
    last_row = df.iloc[-1:]
    
    model = get_model(model_type)
    X_train = train[feature_cols]
    y_train = train["Target"]
    X_last = last_row[feature_cols]
    
    model.fit(X_train, y_train)
    prediction = model.predict(X_last)[0]
    
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_last)
        if probabilities.shape[1] == 2:
            confidence = probabilities[0, 1] if prediction == 1 else probabilities[0, 0]
        else:
            confidence = np.max(probabilities[0])
    else:
        confidence = 0.5
    
    return prediction, confidence, model
