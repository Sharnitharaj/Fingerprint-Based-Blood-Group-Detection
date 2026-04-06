import argparse
import os

import tensorflow as tf
from tensorflow.keras import layers, models


def build_simple_model(input_shape=(256, 256, 3), num_classes=8):
    """Create a small classification model based on a frozen VGG16 base.

    The structure mirrors what you might have used in Colab and
    guarantees the same number of outputs as `classes` in `app.py`.
    """
    base = tf.keras.applications.VGG16(
        include_top=False, weights="imagenet", input_shape=input_shape
    )
    base.trainable = False

    model = models.Sequential([
        base,
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def prepare_datasets(data_dir, image_size=(256, 256), batch_size=32):
    """Load training/validation sets from a directory tree.

    ``data_dir`` should contain ``train/`` and ``val/`` subfolders, each
    of which has one directory per class (A+, A-, etc.).  This is the
    standard layout expected by ``image_dataset_from_directory``.
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        image_size=image_size,
        batch_size=batch_size,
    )

    # scale to [0,1]
    normalizer = layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (normalizer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalizer(x), y))

    return train_ds, val_ds


def main():
    parser = argparse.ArgumentParser(description="Train bloodgroup model locally")
    parser.add_argument("--data-dir", required=True,
                        help="root directory containing train/ and val/ subfolders")
    parser.add_argument("--output", default="bloodgroup/models/vggbest_model.h5",
                        help="where to save the trained model")
    parser.add_argument("--batch", type=int, default=32, help="batch size")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs")
    args = parser.parse_args()

    train_ds, val_ds = prepare_datasets(
        args.data_dir, batch_size=args.batch, image_size=(256, 256)
    )

    class_names = train_ds.class_names
    print("Detected classes:", class_names)

    # Save class names for prediction app
    import json
    with open(os.path.join(os.path.dirname(args.output), 'class_names.json'), 'w') as f:
        json.dump(class_names, f)

    model = build_simple_model(input_shape=(256, 256, 3), num_classes=len(class_names))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
    )

    model.save(args.output)
    print("model saved to", args.output)


if __name__ == "__main__":
    main()
