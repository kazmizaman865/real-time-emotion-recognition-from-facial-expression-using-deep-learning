import argparse

import cv2
import numpy as np
from tensorflow.keras.models import load_model


EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run realtime facial emotion recognition."
    )
    parser.add_argument(
        "--model",
        default="emotion_model.keras",
        help="Path to a trained Keras or HDF5 model.",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="Minimum confidence required before displaying a label.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be between 0 and 1.")
    model = load_model(args.model)

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_detector.empty():
        raise RuntimeError("Could not load the OpenCV Haar cascade face detector.")

    video = cv2.VideoCapture(args.camera)
    if not video.isOpened():
        video.release()
        raise RuntimeError(
            f"Could not open camera index {args.camera}. "
            "Try another index or check Windows camera permissions."
        )

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                print("The webcam stopped returning frames.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(48, 48),
            )

            for x, y, w, h in faces:
                face = gray[y : y + h, x : x + w]
                face = cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)
                face = face.astype("float32") / 255.0
                face = np.reshape(face, (1, 48, 48, 1))

                prediction = model.predict(face, verbose=0)[0]
                emotion_index = int(np.argmax(prediction))
                confidence = float(prediction[emotion_index])

                cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 2)
                if confidence >= args.confidence:
                    label = f"{EMOTIONS[emotion_index]} {confidence:.0%}"
                else:
                    label = "Unknown"

                label_width, label_height = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    2,
                )[0]
                label_y = max(y, label_height + 12)
                cv2.rectangle(
                    frame,
                    (x, label_y - label_height - 12),
                    (x + label_width + 8, label_y),
                    (50, 50, 255),
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (x + 4, label_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Real-Time Facial Emotion Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
