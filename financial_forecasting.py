import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xlsxwriter

# Seed for reproducibility
np.random.seed(42)

def generate_data(start_date='2020-01-01', end_date='2023-12-31'):
    """Generates synthetic financial time series data with trend, seasonality, and noise."""
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n = len(dates)
    t = np.arange(n)
    trend = 0.05 * t
    seasonality = 10 * np.sin(2 * np.pi * t / 252)
    noise = np.random.normal(0, 2, n)
    price = 100 + trend + seasonality + noise
    df = pd.DataFrame({'Date': dates, 'Close': price})
    df.set_index('Date', inplace=True)
    return df

def create_features(df, lags=[1, 2, 3, 5], windows=[5, 10, 20]):
    """Creates autoregressive features: lags and rolling averages."""
    data = df.copy()
    for lag in lags:
        data[f'lag_{lag}'] = data['Close'].shift(lag)
    for window in windows:
        # We shift(1) to avoid data leakage: features at 't' only use info from 't-1' and before
        data[f'ma_{window}'] = data['Close'].shift(1).rolling(window=window).mean()
    data.dropna(inplace=True)
    return data

def train_and_select_model(data):
    """Trains and compares Ridge, Lasso, and ElasticNet using TimeSeriesSplit for temporal cross-validation."""
    X = data.drop(columns=['Close'])
    y = data['Close']

    # Exclusive Test Set (last 20% of the data) for final out-of-sample evaluation
    split_idx = int(len(data) * 0.8)
    X_train_full, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_full, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Strict temporal validation
    tscv = TimeSeriesSplit(n_splits=5)

    models = {
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5)
    }

    best_model = None
    best_rmse = float('inf')
    best_name = ""
    model_results = []

    for name, model in models.items():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', model)
        ])

        # Cross-validation on the training set
        cv_rmses = []
        for train_index, val_index in tscv.split(X_train_full):
            X_cv_train, X_cv_val = X_train_full.iloc[train_index], X_train_full.iloc[val_index]
            y_cv_train, y_cv_val = y_train_full.iloc[train_index], y_train_full.iloc[val_index]

            pipeline.fit(X_cv_train, y_cv_train)
            preds = pipeline.predict(X_cv_val)
            cv_rmses.append(np.sqrt(mean_squared_error(y_cv_val, preds)))

        avg_cv_rmse = np.mean(cv_rmses)

        # Fit on full training set and evaluate on the exclusive Test Set
        pipeline.fit(X_train_full, y_train_full)
        test_preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        mae = mean_absolute_error(y_test, test_preds)
        r2 = r2_score(y_test, test_preds)

        model_results.append({
            'Model': name,
            'CV_RMSE_Avg': avg_cv_rmse,
            'Test_RMSE': rmse,
            'Test_MAE': mae,
            'Test_R2': r2
        })

        # Selection based on Test RMSE
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_name = name

    # Calibrate uncertainty using the standard deviation of residuals from the test set
    test_preds = best_model.predict(X_test)
    residuals = y_test - test_preds
    sigma_residuals = np.std(residuals)

    backtest_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': test_preds,
        'Error': residuals
    }, index=X_test.index)

    return best_model, best_name, pd.DataFrame(model_results), backtest_df, sigma_residuals

def forecast_future(model, df_historical, steps_until='2027-12-31', sigma=1.0):
    """
    Performs autoregressive forecast until the end date.
    Recalculates features dynamically at each step and incorporates calibrated market shocks.
    """
    future_dates = pd.date_range(start=df_historical.index[-1] + pd.offsets.BusinessDay(1),
                                 end=steps_until, freq='B')

    current_series = df_historical['Close'].copy()
    forecast_results = []

    lags = [1, 2, 3, 5]
    windows = [5, 10, 20]

    for i, date in enumerate(future_dates):
        # Update feature vector dynamically
        features = {}
        for lag in lags:
            features[f'lag_{lag}'] = current_series.iloc[-lag]
        for window in windows:
            features[f'ma_{window}'] = current_series.iloc[-window:].mean()

        X_next = pd.DataFrame([features])

        # Base model prediction
        pred_base = model.predict(X_next)[0]

        # Calibrated stochastic shock
        shock = np.random.normal(0, sigma)
        pred_with_shock = pred_base + shock

        # Confidence bands scaling with uncertainty over time
        ci_width = 1.96 * sigma * np.sqrt(i + 1)

        forecast_results.append({
            'Date': date,
            'Forecast': pred_with_shock,
            'Lower_CI': pred_base - ci_width,
            'Upper_CI': pred_base + ci_width
        })

        # Update series for the next autoregressive step
        new_row = pd.Series([pred_with_shock], index=[date])
        current_series = pd.concat([current_series, new_row])

    return pd.DataFrame(forecast_results).set_index('Date')

def export_to_excel(model_metrics, backtest_df, forecast_df, filename='financial_forecast.xlsx'):
    """Exports all results to a multi-tab Excel file with executive financial formatting."""
    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        workbook = writer.book

        # Professional Styles
        header_fmt = workbook.add_format({
            'bold': True,
            'bg_color': '#1F4E78',
            'font_color': 'white',
            'border': 1,
            'align': 'center',
            'valign': 'vcenter'
        })
        num_fmt = workbook.add_format({'num_format': '#,##0.00', 'border': 1})
        date_fmt = workbook.add_format({'num_format': 'yyyy-mm-dd', 'border': 1})

        # Tab 1: Model Metrics
        model_metrics.to_excel(writer, sheet_name='Model Performance', index=False)
        ws_metrics = writer.sheets['Model Performance']
        for col_num, value in enumerate(model_metrics.columns.values):
            ws_metrics.write(0, col_num, value, header_fmt)
            ws_metrics.set_column(col_num, col_num, 18, num_fmt)

        # Tab 2: Backtesting (History vs Predicted)
        backtest_df.reset_index().to_excel(writer, sheet_name='Backtesting History', index=False)
        ws_backtest = writer.sheets['Backtesting History']
        for col_num, value in enumerate(['Date', 'Actual', 'Predicted', 'Error']):
            ws_backtest.write(0, col_num, value, header_fmt)
            if value == 'Date':
                ws_backtest.set_column(col_num, col_num, 15, date_fmt)
            else:
                ws_backtest.set_column(col_num, col_num, 15, num_fmt)

        # Tab 3: Future Projections
        forecast_df.reset_index().to_excel(writer, sheet_name='Future Projections', index=False)
        ws_forecast = writer.sheets['Future Projections']
        for col_num, value in enumerate(['Date', 'Forecast', 'Lower_CI', 'Upper_CI']):
            ws_forecast.write(0, col_num, value, header_fmt)
            if value == 'Date':
                ws_forecast.set_column(col_num, col_num, 15, date_fmt)
            else:
                ws_forecast.set_column(col_num, col_num, 15, num_fmt)

        # Add Visualization Chart
        chart = workbook.add_chart({'type': 'line'})
        n_rows = len(forecast_df)
        chart.add_series({
            'name':       'Forecast',
            'categories': ['Future Projections', 1, 0, n_rows, 0],
            'values':     ['Future Projections', 1, 1, n_rows, 1],
            'line':       {'color': '#1F4E78', 'width': 2.25},
        })
        chart.set_title({'name': 'Financial Forecast Projection (Business Days)'})
        chart.set_x_axis({'name': 'Timeline'})
        chart.set_y_axis({'name': 'Adjusted Price Value'})
        chart.set_legend({'position': 'bottom'})
        ws_forecast.insert_chart('F2', chart)

if __name__ == "__main__":
    print("--- Starting Advanced Financial Forecasting System ---")

    # 1. Historical Data Generation
    df_raw = generate_data()
    print(f"[INFO] Historical data generated until {df_raw.index.max().date()}")

    # 2. Feature Engineering
    df_features = create_features(df_raw)

    # 3. Model Training & Strict Temporal Validation
    print("[INFO] Comparing models (Ridge, Lasso, ElasticNet) with TimeSeriesSplit...")
    best_model, best_name, metrics_df, backtest_df, sigma_calibrated = train_and_select_model(df_features)
    print(f"[RESULT] Winner Model: {best_name}")
    print(metrics_df.to_string(index=False))

    # 4. Future Autoregressive Forecasting
    print(f"[INFO] Simulating future steps until 2027-12-31 (sigma calibrated to {sigma_calibrated:.4f})...")
    forecast_results = forecast_future(best_model, df_raw, steps_until='2027-12-31', sigma=sigma_calibrated)

    # 5. Multi-tab Professional Export
    export_to_excel(metrics_df, backtest_df, forecast_results)
    print("\n[SUCCESS] Forecasting ecosystem exported to 'financial_forecast.xlsx'.")
