from pathlib import Path

import tensorflow as tf


interpreter = tf.lite.Interpreter(
    model_path=str(Path(__file__).resolve().parent.parent / "artifacts" / "recommendation_model.tflite")
)

interpreter.allocate_tensors()

print("INPUTS:")
for tensor in interpreter.get_input_details():
    print(tensor)

print("\nOUTPUTS:")
for tensor in interpreter.get_output_details():
    print(tensor)
