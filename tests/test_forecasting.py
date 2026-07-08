import pandas as pd
from src.forecasting import forecast_price_arima, evaluate_forecast


def test_forecast_price_arima():
    series = pd.Series([100, 105, 102, 110, 115, 120, 125, 130])
    forecast = forecast_price_arima(series, steps=2, order=(1,1,1), seasonal_order=(0,0,0,0))
    assert len(forecast) == 2


def test_evaluate_forecast():
    actual = pd.Series([10, 12])
    pred = pd.Series([11, 13])
    metrics = evaluate_forecast(actual, pred)
    assert metrics["mae"] == 1
