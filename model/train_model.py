import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# REPRODUCIBILITY
# =====================================

np.random.seed(42)
tf.random.set_seed(42)

# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "energydata_complete.csv"

MODEL_PATH = BASE_DIR / "model" / "ann_energy_model.keras"

SCALER_PATH = BASE_DIR / "model" / "scalers.pkl"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

print("\nLOADING DATASET...")

data = pd.read_csv(DATA_PATH)

data = data.drop_duplicates()
data = data.dropna()

# =====================================
# DATA PREPROCESSING
# =====================================

data["date"] = pd.to_datetime(data["date"])

data["hour"] = data["date"].dt.hour
data["day"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["weekday"] = data["date"].dt.dayofweek

data = data.drop(columns=["date"])

X = data.drop(columns=["Appliances"])
y = data["Appliances"]

feature_names = list(X.columns)

print("Dataset Shape:", data.shape)
print("Input Features:", len(feature_names))

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =====================================
# FEATURE SCALING
# =====================================

x_scaler = MinMaxScaler()

X_train = x_scaler.fit_transform(X_train)

X_test = x_scaler.transform(X_test)

# =====================================
# TARGET SCALING
# =====================================

y_scaler = MinMaxScaler()

y_train_scaled = y_scaler.fit_transform(
    y_train.values.reshape(-1, 1)
)

# =====================================
# IMPROVED ANN ARCHITECTURE
# =====================================

print("\nCREATING IMPROVED ANN MODEL...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(X_train.shape[1],)
    ),

    tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(0.001)
    ),

    tf.keras.layers.Dropout(0.15),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.10),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="linear"
    )

])

# =====================================
# COMPILE MODEL
# =====================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),

    loss="huber",

    metrics=["mae"]

)

model.summary()

# =====================================
# CALLBACKS
# =====================================

early_stop = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=12,

    restore_best_weights=True

)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=5,

    min_lr=0.00001

)

# =====================================
# TRAIN ANN MODEL
# =====================================

print("\nSTARTING ANN TRAINING...")

history = model.fit(

    X_train,

    y_train_scaled,

    epochs=100,

    batch_size=64,

    validation_split=0.20,

    callbacks=[
        early_stop,
        reduce_lr
    ],

    verbose=1

)

# =====================================
# MODEL EVALUATION
# =====================================

print("\nEVALUATING MODEL...")

predictions_scaled = model.predict(
    X_test,
    verbose=0
)

predictions = y_scaler.inverse_transform(
    predictions_scaled
)

actual = y_test.values.reshape(-1, 1)

mae = mean_absolute_error(
    actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predictions
    )
)

r2 = r2_score(
    actual,
    predictions
)

# =====================================
# DISPLAY RESULTS
# =====================================

print("\n================================")
print("       MODEL PERFORMANCE")
print("================================")

print(f"MAE SCORE  : {mae:.2f} Wh")

print(f"RMSE SCORE : {rmse:.2f} Wh")

print(f"R2 SCORE   : {r2:.4f}")

print("================================")

# =====================================
# SAVE MODEL
# =====================================

model.save(MODEL_PATH)

joblib.dump(

    {
        "x_scaler": x_scaler,

        "y_scaler": y_scaler,

        "feature_names": feature_names

    },

    SCALER_PATH

)

print("\nMODEL SAVED SUCCESSFULLY!")

print("Model:", MODEL_PATH)

print("Scalers:", SCALER_PATH)

print("\nANN TRAINING COMPLETED!")