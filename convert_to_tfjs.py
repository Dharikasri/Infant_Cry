import tensorflow as tf
import tensorflowjs as tfjs

# Load your .keras model
model = tf.keras.models.load_model("infant_cry_cnn_v1.keras")

# Convert & save to tfjs format
tfjs.converters.save_keras_model(model, "./tfjs_model")
