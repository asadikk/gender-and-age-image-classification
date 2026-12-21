"""Two-output Keras models. Both take RGB images with pixel values in 0-255."""
import keras
from keras import layers


def _augment(x):
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.04, fill_mode="nearest")(x)
    x = layers.RandomZoom(0.1, fill_mode="nearest")(x)
    return layers.RandomContrast(0.2, value_range=(0, 255))(x)


def _heads(features, age_mean, age_std):
    gender = layers.Dense(1, activation="sigmoid", name="gender_output")(features)
    # Predict a standardised age, then convert to years, so training starts near
    # the mean age instead of at zero.
    age = layers.Dense(1, name="age_standardised")(features)
    age = layers.Rescaling(age_std, offset=age_mean, name="age_output")(age)
    return {"gender_output": gender, "age_output": age}


def build_baseline(size, age_mean, age_std):
    """The small CNN from experiment.ipynb."""
    inputs = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 255)(_augment(inputs))
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    return keras.Model(inputs, _heads(x, age_mean, age_std), name="baseline")


def build_mobilenet(size, age_mean, age_std, weights="imagenet"):
    """MobileNetV2 pretrained on ImageNet. The backbone starts frozen."""
    # The "224" ImageNet weights are used at every size; the network is fully
    # convolutional, so they transfer to other input sizes.
    backbone = keras.applications.MobileNetV2(
        include_top=False, weights=weights, input_shape=(224, 224, 3)
    )
    if size != 224:
        resized = keras.applications.MobileNetV2(
            include_top=False, weights=None, input_shape=(size, size, 3)
        )
        resized.set_weights(backbone.get_weights())
        backbone = resized
    backbone.name = "backbone"
    backbone.trainable = False

    inputs = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(_augment(inputs))
    x = backbone(x, training=False)  # keep BatchNorm statistics fixed
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inputs, _heads(x, age_mean, age_std), name="mobilenet")


def unfreeze(model, from_layer="block_7_expand"):
    """Make the backbone trainable from `from_layer` up, except BatchNorm."""
    backbone = model.get_layer("backbone")
    backbone.trainable = True
    reached = False
    for layer in backbone.layers:
        reached = reached or layer.name == from_layer
        layer.trainable = reached and not isinstance(layer, layers.BatchNormalization)
    if not reached:
        raise ValueError(f"No layer named {from_layer}")


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={
            "gender_output": keras.losses.BinaryCrossentropy(),
            "age_output": keras.losses.MeanAbsoluteError(),
        },
        # Age error is in years (about 5-12) and would otherwise drown out gender.
        loss_weights={"gender_output": 1.0, "age_output": 0.05},
        metrics={
            "gender_output": [keras.metrics.BinaryAccuracy(name="accuracy")],
            "age_output": [keras.metrics.MeanAbsoluteError(name="mae")],
        },
    )
