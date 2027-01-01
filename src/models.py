"""The three model builders. All take the same (64, 64, 1) input scaled to 0-1."""
from keras import Input, Model, Sequential, applications, layers

from src.data import CLASSES, MAP_SIZE

INPUT_SHAPE = (MAP_SIZE, MAP_SIZE, 1)


def build_custom_cnn(config):
    """Small CNN trained from scratch: one conv block per entry in config['filters']."""
    model = Sequential([Input(INPUT_SHAPE)], name="custom_cnn")
    for filters in config["filters"]:
        # BatchNorm has its own offset, so the convolution does not need a bias.
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        # Keras' default momentum (0.99) updates the running averages so slowly that
        # validation scores stay far too low in the first epochs.
        model.add(layers.BatchNormalization(momentum=config["batchnorm_momentum"]))
        model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(config["dropout"]))
    model.add(layers.Dense(len(CLASSES), activation="softmax"))
    return model


def _build_transfer_model(config, backbone_class, preprocessing, name):
    size = config["image_size"]
    backbone = backbone_class(include_top=False, weights=config["weights"],
                              input_shape=(size, size, 3))
    backbone.trainable = False

    inputs = Input(INPUT_SHAPE)
    # Resizing and ImageNet scaling live inside the model, so the dashboard can
    # send the same 64x64 map to any of the three models.
    x = layers.Concatenate()([inputs, inputs, inputs])
    x = layers.Resizing(size, size, interpolation="nearest")(x)
    x = preprocessing(x)
    # training=False keeps BatchNorm statistics fixed, also during fine-tuning.
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(config["dropout"])(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return Model(inputs, outputs, name=name)


def build_mobilenetv2(config):
    # Same as mobilenet_v2.preprocess_input: pixels from 0..1 to -1..1.
    return _build_transfer_model(config, applications.MobileNetV2,
                                 layers.Rescaling(2.0, offset=-1.0), "mobilenetv2")


def build_resnet50(config):
    # Same as resnet50.preprocess_input: pixels 0..255 minus the ImageNet mean (B, G, R).
    return _build_transfer_model(config, applications.ResNet50,
                                 layers.Rescaling(255.0, offset=[-103.939, -116.779, -123.68]),
                                 "resnet50")


BUILDERS = {
    "custom_cnn": build_custom_cnn,
    "mobilenetv2": build_mobilenetv2,
    "resnet50": build_resnet50,
}


def build_model(config):
    return BUILDERS[config["name"]](config)


def unfreeze_top(model, first_layer):
    """Make the backbone trainable from first_layer onwards, except BatchNorm."""
    backbone = next(layer for layer in model.layers if isinstance(layer, Model))
    names = [layer.name for layer in backbone.layers]
    start = names.index(first_layer)
    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
