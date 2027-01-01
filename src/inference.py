"""Single-wafer inference, used by both the evaluation and the dashboard."""
import time

import tensorflow as tf

from src.data import MAP_SIZE, to_model_input


def make_predictor(model):
    """Compile the model call. This avoids the overhead model.predict() adds per call."""
    @tf.function(input_signature=[tf.TensorSpec((None, MAP_SIZE, MAP_SIZE, 1), tf.float32)])
    def predictor(batch):
        return model(batch, training=False)
    return predictor


def timed_predict(predictor, wafer):
    """Return (9 class probabilities, milliseconds) for one 64x64 map.

    Only the model call is timed. .numpy() is inside the timer because a GPU
    returns before the work is finished; asking for the values waits for it.
    """
    batch = tf.constant(to_model_input(wafer))
    start = time.perf_counter()
    probabilities = predictor(batch).numpy()[0]
    return probabilities, (time.perf_counter() - start) * 1000
