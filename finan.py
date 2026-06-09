import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 12,
    "axes.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "legend.frameon": False
})

ticker = "PETR4.SA"

dados = yf.download(
    ticker,
    start="2010-04-01",
    end="2026-04-01",
    auto_adjust=True,
    progress=False
)

if dados.empty:
    raise ValueError("Nenhum dado foi retornado pelo Yahoo Finance.")

if isinstance(dados.columns, pd.MultiIndex):
    close = dados["Close"].iloc[:, 0]
else:
    close = dados["Close"]

if getattr(dados.index, "tz", None) is not None:
    dados.index = dados.index.tz_localize(None)

dataset = close.values.reshape(-1, 1)

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

look_back = 60

xtrain = []
ytrain = []

for i in range(look_back, len(scaled_data)):
    xtrain.append(scaled_data[i - look_back:i, 0])
    ytrain.append(scaled_data[i, 0])

xtrain = np.array(xtrain)
ytrain = np.array(ytrain)

xtrain = xtrain.reshape(
    xtrain.shape[0],
    xtrain.shape[1],
    1
)

model = Sequential([
    Input(shape=(look_back, 1)),
    LSTM(50),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

model.fit(
    xtrain,
    ytrain,
    epochs=10,
    batch_size=32,
    verbose=1
)

last_sequence = scaled_data[-look_back:]

current_batch = last_sequence.reshape(
    (1, look_back, 1)
)

predict_days = 1000

predictions = []

for _ in range(predict_days):

    next_value = model.predict(
        current_batch,
        verbose=0
    )

    predictions.append(next_value[0, 0])

    current_batch = np.concatenate(
        (
            current_batch[:, 1:, :],
            next_value.reshape(1, 1, 1)
        ),
        axis=1
    )

future = scaler.inverse_transform(
    np.array(predictions).reshape(-1, 1)
)

last_date = dados.index[-1]

future_dates = pd.bdate_range(
    start=last_date + pd.Timedelta(days=1),
    periods=predict_days
)

plt.figure(figsize=(10, 5))

plt.plot(
    dados.index,
    close,
    color="k",
    label="PETR4"
)

plt.plot(
    future_dates,
    future,
    color="r",
    linestyle="--",
    label="LSTM"
)

plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()

plt.tight_layout()
plt.show()