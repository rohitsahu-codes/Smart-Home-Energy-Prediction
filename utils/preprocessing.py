import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "dataset" / "energydata_complete.csv"

# Load dataset
data = pd.read_csv(DATA_PATH)

print("DATASET LOADED SUCCESSFULLY")
print("Original Shape:", data.shape)

# Remove duplicate records
data = data.drop_duplicates()

# Handle missing values
data = data.dropna()

# Extract date features
data['date'] = pd.to_datetime(data['date'])

data['hour'] = data['date'].dt.hour
data['day'] = data['date'].dt.day
data['month'] = data['date'].dt.month
data['weekday'] = data['date'].dt.dayofweek

# Drop original date column
data = data.drop(columns=['date'])

# Separate input and output
X = data.drop(columns=['Appliances'])
y = data['Appliances']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# Normalize input features
scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Normalize target values
y_scaler = MinMaxScaler()

y_train = y_scaler.fit_transform(
    y_train.values.reshape(-1, 1)
)

y_test = y_scaler.transform(
    y_test.values.reshape(-1, 1)
)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")

print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])
print("Input Features:", X_train.shape[1])

print("\nDATA IS READY FOR ANN TRAINING!")