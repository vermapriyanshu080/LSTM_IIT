import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import numpy as np
# load data
df = pd.read_csv("final_forecastingc.csv")

# convert timestamp (data looks like "01-01-2025 00:00" -> DD-MM-YYYY HH:MM)
df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d-%m-%Y %H:%M')

# drop rows with missing/invalid timestamps (avoid NaT in index)
before_rows = len(df)
df = df.dropna(subset=['timestamp'])
after_rows = len(df)
if after_rows < before_rows:
    print(f"Dropped {before_rows - after_rows} rows with invalid timestamps")

# sort
df = df.sort_values('timestamp')

# set index to timestamp so time is the x-axis
df.set_index('timestamp', inplace=True)

# fill missing values in load
df['load'] = df['load'].interpolate()

print(df.head())

# when timestamp is the index, just plot y='load' (index will be x)
df.plot(y='load')
plt.xlabel('timestamp')
plt.ylabel('load')
plt.title('Load vs Time')
plt.show()
#------train-test split-----------------------------------------------
# ------------------ SPLIT DATA ------------------

split_index = int(len(df) * 0.8)   # 80% train, 20% test

train_df = df.iloc[:split_index]
test_df  = df.iloc[split_index:]

print("Train size:", len(train_df))
print("Test size:", len(test_df))

#------------------------------part 1-----------------------------------------------
from statsmodels.tsa.seasonal import STL

period = 96   # change if needed

stl = STL(train_df['load'], period=period)
result = stl.fit()

trend = result.trend
seasonal = result.seasonal
residual = result.resid

# plot STL components (observed, trend, seasonal, residual)
fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)

train_df['load'].plot(ax=axes[0])
axes[0].set_title('Observed')

trend.plot(ax=axes[1])
axes[1].set_title('Trend')

seasonal.plot(ax=axes[2])
axes[2].set_title('Seasonal')

residual.plot(ax=axes[3])
axes[3].set_title('Residual')

plt.tight_layout()
plt.show()

trend_hourly = trend.resample('1h').mean()
trend_hourly = trend_hourly.dropna()

# Limit trend to at most the last 180 days, or all available if less
available_days = (trend_hourly.index[-1] - trend_hourly.index[0]).days
window_days = min(180, available_days)
cutoff = trend_hourly.index[-1] - pd.Timedelta(days=window_days)
trend_hourly = trend_hourly.loc[trend_hourly.index >= cutoff]

#--------------------------------part 2-----------------------------------------------
from pmdarima import auto_arima

# Downsample to hourly data to reduce memory usage (84k samples -> ~5.6k samples)
train_hourly = train_df['load'].resample('1h').mean().dropna()

# For 15-minute data, daily seasonality is 96 (24 hours * 4 quarters per hour)
# For hourly data, daily seasonality is 24
# To avoid large state-space models that cause memory errors, use a simpler
# non-seasonal ARIMA (Prophet is already handling most seasonality).
sarima_model = auto_arima(
    train_hourly,
    seasonal=False,
    m=24,               # kept for completeness, but ignored since seasonal=False
    trace=True,
    suppress_warnings=True,
    max_p=2,            # very small AR order
    max_q=2,            # very small MA order
    max_order=3,        # limit total order (p+q)
    stepwise=True,
    error_action="ignore"
)

print(sarima_model.summary())
#--------------------------------part 3-----------------------------------------------
# Use the seasonal and residual Series from STL decomposition, not from train_df
sr = seasonal + residual
prophet_df = sr.reset_index()
prophet_df.columns = ['ds', 'y']
for lag in range(1, 8):   # past 7 steps (you can increase)
    prophet_df[f'lag_{lag}'] = prophet_df['y'].shift(lag)

prophet_df.dropna(inplace=True)
from prophet import Prophet

model = Prophet(daily_seasonality=True,
                weekly_seasonality=True)

# add lag regressors
for lag in range(1, 8):
    model.add_regressor(f'lag_{lag}')

model.fit(prophet_df)
#--------------------------------part 4-----------------------------------------------
forecast_steps = len(test_df)

# SARIMA trend forecast (hourly predictions)
trend_forecast_hourly = sarima_model.predict(n_periods=int(forecast_steps/4))
# Interpolate back to 15-minute intervals

# Create hourly index for forecast
hourly_forecast_index = pd.date_range(
    start=train_hourly.index[-1] + pd.Timedelta(hours=1),
    periods=len(trend_forecast_hourly),
    freq='1h'
)
# Create 15-minute index for interpolation
quarterly_forecast_index = pd.date_range(
    start=train_df.index[-1] + pd.Timedelta(minutes=15),
    periods=forecast_steps,
    freq='15min'
)
# Interpolate hourly forecast to 15-minute intervals
interp_func = interp1d(
    hourly_forecast_index.astype(np.int64),
    trend_forecast_hourly,
    kind='linear',
    fill_value='extrapolate',
    bounds_error=False
)
trend_forecast = interp_func(quarterly_forecast_index.astype(np.int64))

# Prophet future dataframe
future = model.make_future_dataframe(periods=forecast_steps, freq='15min')

# create lag values for future
last_values = prophet_df['y'].iloc[-7:].values

for i, lag in enumerate(range(1, 8)):
    future[f'lag_{lag}'] = last_values[-i-1]

forecast_prophet = model.predict(future)
#-----combine them-----
final_forecast = (
    forecast_prophet['yhat'].tail(forecast_steps).values +
    trend_forecast[:forecast_steps]
)
#---------compare with test data-----
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

actual = test_df['load'].values

mape = mean_absolute_percentage_error(actual, final_forecast) * 100
rmse = np.sqrt(mean_squared_error(actual, final_forecast))

print("MAPE:", round(mape,2), "%")
print("RMSE:", round(rmse,2))

#-----------save results to Excel-----
results_df = pd.DataFrame({
    'timestamp': test_df.index,
    'actual_load': actual,
    'forecasted_load': final_forecast
})
results_df.to_excel('forecast_results.xlsx', index=False)
print(f"\nResults saved to 'forecast_results.xlsx'")
print(f"Total rows: {len(results_df)}")

#-----------plot the results-----
plt.figure(figsize=(12,5))
plt.plot(test_df.index, actual, label="Actual")
plt.plot(test_df.index, final_forecast, label="Forecast")
plt.legend()
plt.title("Forecast vs Actual")
plt.show()
