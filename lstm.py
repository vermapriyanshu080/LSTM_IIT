import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def load_and_preprocess(csv_path: str) -> pd.Series:
    """
    Load the quarter-hourly data and return the 15-minute load series.

    Assumes:
    - CSV has columns: 'timestamp', 'load'
    - timestamp format: '%d-%m-%Y %H:%M'
    """
    df = pd.read_csv(csv_path)

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d-%m-%Y %H:%M")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df.set_index("timestamp", inplace=True)

    # Fill short gaps
    df["load"] = df["load"].interpolate()

    # Return original 15‑minute series, already time‑block wise
    return df["load"]


def make_supervised(features: np.ndarray, target: np.ndarray, n_past: int, n_future: int, stride: int = 1):
    """
    Turn feature matrix + 1D target into supervised samples.
    X shape: (samples, n_past, n_features)
    y shape: (samples, n_future)
    """
    if features.ndim != 2:
        raise ValueError("features must be 2D: (time, n_features)")
    if target.ndim != 1:
        raise ValueError("target must be 1D")
    if len(features) != len(target):
        raise ValueError("features and target must have the same length")

    X, y = [], []
    # NOTE: stride controls how often we create a sample.
    # - stride=1 yields heavily overlapping targets (rolling forecasts).
    # - stride=n_future yields non-overlapping multi-step targets (e.g., day-ahead profiles).
    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    for i in range(0, len(target) - n_past - n_future + 1, stride):
        X.append(features[i : i + n_past, :])
        y.append(target[i + n_past : i + n_past + n_future])
    X = np.array(X)
    y = np.array(y)
    return X, y


def peak_weighted_mse(y_true, y_pred):
    """
    Custom loss: up‑weight errors at higher loads so peaks matter more.
    """
    # Ensure float tensors
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    base = tf.square(y_true - y_pred)
    # Normalize by per‑batch max to avoid division by zero
    max_val = tf.reduce_max(tf.abs(y_true)) + 1e-6
    norm_true = y_true / max_val

    # Weight > 1 for high‑load points (tune alpha and threshold if needed)
    alpha = 2.0
    threshold = 0.7
    weights = 1.0 + alpha * tf.nn.relu(norm_true - threshold)

    return tf.reduce_mean(base * weights)


def build_lstm_model(input_timesteps: int, output_steps: int, n_features: int) -> Sequential:
    """
    Deeper LSTM for multi‑step (next‑day) forecasting using past 3 days of 15‑min blocks.
    """
    model = Sequential(
        [
            # First LSTM layer returns sequences so the second LSTM can process them
            LSTM(64, activation="tanh", return_sequences=True, input_shape=(input_timesteps, n_features)),
            # Second LSTM layer summarizes the sequence
            LSTM(32, activation="tanh"),
            Dense(32, activation="relu"),
            Dense(output_steps),
        ]
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, loss=peak_weighted_mse, metrics=["mae"])
    return model


def main():
    # ---------------- CONFIG ----------------
    csv_path = "final_forecastingc.csv"
    blocks_per_day = 96  # 15‑minute data → 96 blocks per day
    past_days = 3  # input window: previous 3 days
    future_days = 1  # forecast horizon: next 1 day
    n_past = past_days * blocks_per_day         # 3 days of 15‑min blocks
    n_future = future_days * blocks_per_day     # next day's 96 blocks
    test_ratio = 0.2
    # More epochs + larger batch for better convergence; EarlyStopping will prevent overfitting
    epochs = 50
    batch_size = 64
    # Create one sample per forecast horizon (prevents overlapping targets when flattening/aligning)
    stride = n_future

    # ------------- LOAD DATA ---------------
    block_series = load_and_preprocess(csv_path)  # 15‑min time‑block series
    values = block_series.values.reshape(-1, 1)

    # ------------- SCALE DATA --------------
    scaler = MinMaxScaler()
    # IMPORTANT: fit scaler on train period only (prevents test leakage)
    split_point = int(len(values) * (1 - test_ratio))  # split in raw 15‑min blocks
    scaler.fit(values[:split_point])
    scaled_values = scaler.transform(values).flatten()

    # -------- FEATURE ENGINEERING ----------
    # 1) Extra feature: mean of the same time block over the previous 3 days.
    #    This captures the pattern of "average of previous days" you used manually.
    avg3 = np.copy(scaled_values)
    offset = blocks_per_day
    for i in range(3 * offset, len(scaled_values)):
        avg3[i] = (
            scaled_values[i - offset]
            + scaled_values[i - 2 * offset]
            + scaled_values[i - 3 * offset]
        ) / 3.0

    # 2) Extra feature: day-of-week of each 15‑min block (0=Monday,...,6=Sunday), normalized to [0,1].
    dow = block_series.index.dayofweek.values.astype(np.float32) / 6.0

    # 3) Extra feature: time-of-day (0 at 00:00, 1 at 23:45), helps the model learn intraday shape.
    tod = (block_series.index.hour * 60 + block_series.index.minute).astype(np.float32)
    tod = tod / tod.max()

    # Stack features: [current_scaled_load, avg_of_prev_3_days, day_of_week_norm, time_of_day_norm]
    feature_matrix = np.stack([scaled_values, avg3, dow, tod], axis=-1)

    # ---------- SUPERVISED DATA ------------
    # X shape: (samples, n_past, n_features)
    # y shape: (samples, n_future) = full next‑day profile block‑wise
    X, y = make_supervised(feature_matrix, scaled_values, n_past=n_past, n_future=n_future, stride=stride)

    # Train‑test split (temporal, based on where the forecast window lands in the raw series)
    # For sample k, y covers indices [k*stride + n_past, k*stride + n_past + n_future)
    y_start_idx = np.arange(len(X)) * stride + n_past
    y_end_idx = y_start_idx + n_future

    train_mask = y_end_idx <= split_point
    test_mask = y_start_idx >= split_point

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # ------------- MODEL -------------------
    tf.random.set_seed(42)
    np.random.seed(42)

    n_features = X_train.shape[-1]
    model = build_lstm_model(input_timesteps=n_past, output_steps=n_future, n_features=n_features)

    es = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
    )
    lr_sched = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
    )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[es, lr_sched],
        shuffle=False,
        verbose=1,
    )

    # ------------- PREDICTIONS -------------
    y_train_pred_scaled = model.predict(X_train)
    y_test_pred_scaled = model.predict(X_test)

    # Inverse scale: y is a sequence of future blocks
    def inverse_scale_y(y_scaled):
        arr = np.asarray(y_scaled)
        flat = arr.reshape(-1, 1)
        inv = scaler.inverse_transform(flat).reshape(arr.shape)
        return inv

    y_train_true = inverse_scale_y(y_train)
    y_train_pred = inverse_scale_y(y_train_pred_scaled)

    y_test_true = inverse_scale_y(y_test)
    y_test_pred = inverse_scale_y(y_test_pred_scaled)

    # ---------- POST‑PROCESSING: PEAK CORRECTION ----------
    def apply_peak_correction(
        y_pred: np.ndarray,
        y_start_idx_all: np.ndarray,
        test_mask: np.ndarray,
        history_values: np.ndarray,
        blocks_per_day: int,
        n_future: int,
        strength: float = 0.7,
        lookback_days: int = 3,
    ) -> np.ndarray:
        """
        Simple rule‑based post‑processing to better match daily peaks.

        For each forecasted 15‑min block, we look at the same block in the
        previous `lookback_days` days and nudge the prediction toward the
        average of those historical values whenever we are under‑predicting.
        """
        corrected = np.array(y_pred, copy=True)
        hist = history_values.flatten()
        test_starts = y_start_idx_all[test_mask]

        for i, start in enumerate(test_starts):
            start = int(start)
            for h in range(n_future):
                idx = start + h
                past_idxs = [idx - d * blocks_per_day for d in range(1, lookback_days + 1)]
                past_idxs = [p for p in past_idxs if 0 <= p < len(hist)]
                if not past_idxs:
                    continue
                ref = hist[past_idxs].mean()
                pred = corrected[i, h]
                # Only boost when we are below the historical reference
                if pred < ref:
                    corrected[i, h] = pred + strength * (ref - pred)
        return corrected

    y_test_pred_corrected = apply_peak_correction(
        y_pred=y_test_pred,
        y_start_idx_all=y_start_idx,
        test_mask=test_mask,
        history_values=values,
        blocks_per_day=blocks_per_day,
        n_future=n_future,
        strength=0.7,
        lookback_days=3,
    )

    # --------------- METRICS ---------------
    # Vector metrics: compare each day-ahead profile as a whole (averaged over horizon)
    train_mape = mean_absolute_percentage_error(y_train_true, y_train_pred) * 100
    train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))

    test_mape = mean_absolute_percentage_error(y_test_true, y_test_pred) * 100
    test_rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))

    test_mape_corr = mean_absolute_percentage_error(y_test_true, y_test_pred_corrected) * 100
    test_rmse_corr = np.sqrt(mean_squared_error(y_test_true, y_test_pred_corrected))

    print(f"Train MAPE (block‑wise): {train_mape:.2f}%")
    print(f"Train RMSE (block‑wise): {train_rmse:.4f}")
    print(f"Test  MAPE (block‑wise, raw):       {test_mape:.2f}%")
    print(f"Test  RMSE (block‑wise, raw):       {test_rmse:.4f}")
    print(f"Test  MAPE (block‑wise, corrected): {test_mape_corr:.2f}%")
    print(f"Test  RMSE (block‑wise, corrected): {test_rmse_corr:.4f}")

    # --------- ALIGN WITH DATES -----------
    # With stride=n_future, concatenating horizons is time-consistent and non-overlapping.
    if len(y_test_true) == 0:
        raise ValueError("No test samples created. Reduce n_past/n_future or increase dataset length.")
    first_test_start = int(y_start_idx[test_mask][0])
    test_index = block_series.index[first_test_start : first_test_start + len(y_test_true) * n_future]

    # Flatten horizons for plotting/saving
    y_test_true_flat = y_test_true.reshape(-1)
    y_test_pred_flat = y_test_pred.reshape(-1)
    y_test_pred_corr_flat = y_test_pred_corrected.reshape(-1)

    # ----------- PLOTS --------------------
    # 1) Forecast vs actual on a recent window of the test set (time‑block‑wise)
    plot_len = min(len(test_index), 96 * 7)  # show up to last 7 days
    plt.figure(figsize=(12, 5))
    plt.plot(test_index[-plot_len:], y_test_true_flat[-plot_len:], label="Actual (Test)")
    plt.plot(test_index[-plot_len:], y_test_pred_flat[-plot_len:], label="Forecast (Raw LSTM)")
    plt.plot(test_index[-plot_len:], y_test_pred_corr_flat[-plot_len:], label="Forecast (Peak‑Corrected)")
    plt.xlabel("Timestamp (15‑min blocks)")
    plt.ylabel("Load")
    plt.title("LSTM Forecast vs Actual (Test Set, Time‑Block‑Wise)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2) Optional: Training history (loss)
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training history")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3) Save test results to Excel for inspection (time‑block wise)
    results_df = pd.DataFrame(
        {
            "timestamp": test_index,
            "actual_load": y_test_true_flat,
            "forecasted_load_raw": y_test_pred_flat,
            "forecasted_load_corrected": y_test_pred_corr_flat,
        }
    )
    results_df.to_excel("lstm_forecast_results.xlsx", index=False)
    print("Saved time‑block‑wise test results to 'lstm_forecast_results.xlsx'")

    # ------------- COMMENT ---------------
    print(
        "\nNote: Achieving MAPE < 2% is quite ambitious and depends heavily on the "
        "data noise and patterns.\n"
        "This LSTM setup can get close on stable, low‑noise series, but you should "
        "tune hyperparameters, try more features, and compare with simpler models."
    )


if __name__ == "__main__":
    main()