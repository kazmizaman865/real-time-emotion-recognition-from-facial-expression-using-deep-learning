import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator


EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff"}


def build_model() -> Sequential:
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.1),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.1),
            Conv2D(256, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.1),
            Flatten(),
            Dense(512, activation="relu"),
            Dropout(0.2),
            Dense(len(EMOTIONS), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_generators(train_dir: Path, validation_dir: Path, batch_size: int):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    validation_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="categorical",
        classes=EMOTIONS,
        shuffle=True,
    )
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="categorical",
        classes=EMOTIONS,
        shuffle=False,
    )
    return train_generator, validation_generator


def save_training_history(history, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_dir / "training_history.png", dpi=150)
    plt.close(figure)


def save_confusion_matrix(model, validation_generator, output_dir: Path) -> None:
    predictions = model.predict(validation_generator, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = validation_generator.classes
    matrix = confusion_matrix(true_labels, predicted_labels)

    figure, axes = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=EMOTIONS,
    ).plot(ax=axes, xticks_rotation=45, cmap="Blues", colorbar=False)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the facial emotion CNN.")
    parser.add_argument("--train-dir", type=Path, default=Path("data/fer2013/train"))
    parser.add_argument("--validation-dir", type=Path, default=Path("data/fer2013/test"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("emotion_model.keras"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")

    if not args.train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {args.train_dir}")
    if not args.validation_dir.is_dir():
        raise FileNotFoundError(
            f"Validation directory not found: {args.validation_dir}"
        )

    for split_name, split_dir in (
        ("Training", args.train_dir),
        ("Validation", args.validation_dir),
    ):
        missing = [
            emotion
            for emotion in EMOTIONS
            if not (split_dir / emotion).is_dir()
            or not any(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in (split_dir / emotion).iterdir()
            )
        ]
        if missing:
            raise SystemExit(
                f"{split_name} data is missing image files for: {', '.join(missing)} "
                f"(checked {split_dir})."
            )

    train_generator, validation_generator = create_generators(
        args.train_dir,
        args.validation_dir,
        args.batch_size,
    )
    model = build_model()
    model.summary()

    history = model.fit(
        train_generator,
        epochs=args.epochs,
        validation_data=validation_generator,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    save_training_history(history, args.output.parent)
    save_confusion_matrix(model, validation_generator, args.output.parent)

    print(f"Model saved to: {args.output.resolve()}")
    print(f"Training plots saved to: {args.output.parent.resolve()}")


if __name__ == "__main__":
    main()
