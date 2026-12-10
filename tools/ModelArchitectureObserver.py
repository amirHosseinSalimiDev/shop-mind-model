from pathlib import Path

import keras

model_path = Path(__file__).resolve().parent.parent / "artifacts" / "recommendation_model.keras"
model = keras.models.load_model(model_path)

# Print the model architecture
model.summary()
