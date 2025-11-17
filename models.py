import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, LSTM, Dropout

def train_svr(X_train, y_train, X_val=None):
    svr = SVR(kernel="rbf", C=50, epsilon=0.1)
    svr.fit(X_train, y_train)
    return svr

def train_rf(X_train, y_train):
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    return rf

def train_xgb(X_train, y_train):
    xgb = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=5, verbosity=0)
    xgb.fit(X_train, y_train)
    return xgb

def build_cnn(input_shape=(12,1)):
    model = Sequential([
        Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def build_lstm(input_shape=(12,1)):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model
