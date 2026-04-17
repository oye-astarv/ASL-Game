import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

# Load CSV
data = pd.read_csv("data/asl_data.csv")

# Features = first 42 columns
X = data.iloc[:, :-1].values  # 42 numbers

# Labels = last column
y = data.iloc[:, -1].values

# Encode letters to numbers (A=0, B=1, ..., Z=25)
le = LabelEncoder()
y = le.fit_transform(y)

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build simple neural network
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(42,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(26, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_test, y_test))

# Save the model
model.save("asl_model.h5")
print("Model saved as asl_model.h5")