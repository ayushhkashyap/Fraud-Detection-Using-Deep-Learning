
import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# -----------------------------
# 1. PROJECT SETTINGS
# -----------------------------

DATASET_PATH = "dataset/creditcard.csv"

os.makedirs("model", exist_ok=True)

FEATURES = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "V7", "V8", "V9", "V10", "V11", "V12",
    "V13", "V14", "V15", "V16", "V17",
    "V18", "V19", "V20", "V21", "V22",
    "V23", "V24", "V25", "V26", "V27",
    "V28", "Amount"
]

np.random.seed(42)
tf.random.set_seed(42)


# -----------------------------
# 2. LOAD DATASET
# -----------------------------

print("Loading dataset...")

data = pd.read_csv(DATASET_PATH)

if "Class" not in data.columns:
    raise ValueError("Dataset must contain a Class column.")

missing = [column for column in FEATURES if column not in data.columns]

if missing:
    raise ValueError("Missing dataset columns: " + ", ".join(missing))

data = data.dropna(subset=FEATURES + ["Class"])

X = data[FEATURES].astype("float32")
y = data["Class"].astype("int32")

print("Total transactions:", len(data))
print("Genuine transactions:", int((y == 0).sum()))
print("Fraud transactions:", int((y == 1).sum()))


# -----------------------------
# 3. SPLIT DATASET
# -----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))


# -----------------------------
# 4. SCALE FEATURES
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "model/scaler.pkl")

print("Feature scaling completed.")


# -----------------------------
# 5. HANDLE CLASS IMBALANCE
# -----------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

# A moderate fraud weight avoids giving the rare class
# excessively high importance.
fraud_weight = min(
    np.sqrt(negative_count / max(positive_count, 1)),
    25.0
)

class_weights = {
    0: 1.0,
    1: float(fraud_weight)
}

print("Class weights:", class_weights)


# -----------------------------
# 6. BUILD ANN MODEL
# -----------------------------

model = Sequential([
    Input(shape=(30,)),

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.30),

    Dense(32, activation="relu"),
    BatchNormalization(),
    Dropout(0.20),

    Dense(16, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.AUC(
            name="pr_auc",
            curve="PR"
        )
    ]
)

model.summary()


# -----------------------------
# 7. TRAIN MODEL
# -----------------------------

early_stopping = EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=5,
    restore_best_weights=True
)

reduce_learning_rate = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

print("Training ANN model...")

history = model.fit(
    X_train_scaled,
    y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=40,
    batch_size=2048,
    class_weight=class_weights,
    callbacks=[
        early_stopping,
        reduce_learning_rate
    ],
    verbose=1
)


# -----------------------------
# 8. SELECT PREDICTION THRESHOLD
# -----------------------------

print("Finding a suitable prediction threshold...")

val_probabilities = model.predict(
    X_val_scaled,
    verbose=0
).ravel()

precisions, recalls, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

# The final precision/recall entries do not have
# a corresponding threshold.
f1_values = (
    2 * precisions[:-1] * recalls[:-1]
    / (precisions[:-1] + recalls[:-1] + 1e-10)
)

# Prefer a balance with at least 20% precision
# and at least 60% recall, if achievable.
valid_indices = np.where(
    (precisions[:-1] >= 0.20) &
    (recalls[:-1] >= 0.60)
)[0]

if len(valid_indices) > 0:
    best_index = valid_indices[
        np.argmax(f1_values[valid_indices])
    ]
else:
    # Fallback: choose the threshold with the
    # highest validation F1-score.
    best_index = int(np.argmax(f1_values))

best_threshold = float(thresholds[best_index])

print("Selected threshold:", round(best_threshold, 4))


# -----------------------------
# 9. EVALUATE ON TEST DATA
# -----------------------------

test_probabilities = model.predict(
    X_test_scaled,
    verbose=0
).ravel()

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    test_predictions
)

print("\n----- FINAL TEST RESULTS -----")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Fraud Precision:", round(precision * 100, 2), "%")
print("Fraud Recall:", round(recall * 100, 2), "%")
print("Fraud F1-Score:", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(matrix)


# -----------------------------
# 10. SAVE MODEL AND RESULTS
# -----------------------------

model.save("model/fraud_model.keras")

with open("model/threshold.json", "w") as file:
    json.dump(
        {"threshold": best_threshold},
        file,
        indent=4
    )

metrics = {
    "accuracy": round(float(accuracy), 6),
    "precision": round(float(precision), 6),
    "recall": round(float(recall), 6),
    "f1_score": round(float(f1), 6),
    "threshold": round(float(best_threshold), 6),
    "confusion_matrix": matrix.tolist()
}

with open("model/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved successfully!")
print("Saved: model/fraud_model.keras")
print("Saved: model/scaler.pkl")
print("Saved: model/threshold.json")
print("Saved: model/metrics.json")
print("\nTraining and evaluation completed.")
