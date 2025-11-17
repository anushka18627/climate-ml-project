"""
Main runner for the Climate ML project.

Usage:
    python src/main.py --demo
    python src/main.py --csv data/yourfile.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import create_lag_features, scale_train_test, evaluate
from models import train_svr, train_rf, train_xgb, build_cnn, build_lstm

def generate_demo_data():
    np.random.seed(42)
    months = np.arange(0, 480)
    temp_anomaly = np.sin(months/12.0) + np.random.normal(0, 0.1, len(months))
    df = pd.DataFrame({"month": months, "temp_anomaly": temp_anomaly})
    return df

def run_pipeline(df, demo=False):
    df_lag = create_lag_features(df, col="temp_anomaly", lag=12)
    X = df_lag.drop("temp_anomaly", axis=1).values
    y = df_lag["temp_anomaly"].values

    # train-test split (time series)
    split = int(0.8*len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train_s, X_test_s, scaler = scale_train_test(X_train, X_test)

    results = {}

    # SVR
    svr = train_svr(X_train_s, y_train)
    y_pred = svr.predict(X_test_s)
    results['SVR'] = evaluate(y_test, y_pred)

    # RF
    rf = train_rf(X_train_s, y_train)
    y_pred = rf.predict(X_test_s)
    results['RF'] = evaluate(y_test, y_pred)

    # XGBoost
    xgb = train_xgb(X_train_s, y_train)
    y_pred = xgb.predict(X_test_s)
    results['XGBoost'] = evaluate(y_test, y_pred)

    # CNN
    X_train_c = X_train_s.reshape(-1, 12, 1)
    X_test_c = X_test_s.reshape(-1, 12, 1)
    cnn = build_cnn(input_shape=(12,1))
    cnn.fit(X_train_c, y_train, epochs=15, batch_size=32, verbose=0)
    y_pred = cnn.predict(X_test_c).flatten()
    results['CNN'] = evaluate(y_test, y_pred)

    # LSTM
    lstm = build_lstm(input_shape=(12,1))
    lstm.fit(X_train_c, y_train, epochs=20, batch_size=32, verbose=0)
    y_pred = lstm.predict(X_test_c).flatten()
    results['LSTM'] = evaluate(y_test, y_pred)

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run with demo data")
    parser.add_argument("--csv", type=str, help="Path to CSV file (month,temp_anomaly)")
    args = parser.parse_args()

    if args.demo:
        df = generate_demo_data()
    elif args.csv:
        df = pd.read_csv(args.csv)
    else:
        print("Provide --demo or --csv path. Exiting.")
        exit(1)

    results = run_pipeline(df)
    import json
    print(json.dumps(results, indent=2))
