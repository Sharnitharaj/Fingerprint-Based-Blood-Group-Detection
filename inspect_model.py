import tensorflow as tf
from pathlib import Path

MODEL = Path("bloodgroup/models/vggbest_model.h5")
model = tf.keras.models.load_model(str(MODEL))
model.summary()