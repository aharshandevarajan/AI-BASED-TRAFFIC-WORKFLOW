import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical
import os


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    # Convert time to minutes from midnight for simplicity
    time_split = df["time"].str.split(":", expand=True).astype(int)
    df["minutes"] = time_split[0] * 60 + time_split[1]
    features = df[["minutes", "vehicle_count"]].values.astype(float)
    labels = df["congestion_level"].values
    return features, labels


def create_sequences(features, labels, seq_len=5):
    X, y = [], []
    for i in range(len(features) - seq_len):
        X.append(features[i : i + seq_len])
        y.append(labels[i + seq_len])
    return np.array(X), np.array(y)


def build_and_train(csv_path: str = "traffic_data.csv", model_path: str = "traffic_lstm.h5"):
    features, labels = load_data(csv_path)

    # Scale features
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Encode labels
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    labels_cat = to_categorical(labels_encoded, num_classes=num_classes)

    # Sequence data
    seq_len = 5
    X, y = create_sequences(features_scaled, labels_cat, seq_len=seq_len)

    # Build simple LSTM model
    model = Sequential()
    model.add(LSTM(32, input_shape=(seq_len, X.shape[2]), return_sequences=False))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(X, y, epochs=50, batch_size=8, verbose=0)

    # Save model and preprocessing objects
    model.save(model_path)

    # Save scaler and label encoder as numpy objects for simplicity
    np.save("scaler_min.npy", scaler.data_min_)
    np.save("scaler_max.npy", scaler.data_max_)
    np.save("label_classes.npy", label_encoder.classes_)

    print(f"Model trained and saved to {model_path}")


if __name__ == "__main__":
    csv = os.path.join(os.path.dirname(__file__), "traffic_data.csv")
    build_and_train(csv_path=csv)

