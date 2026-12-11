import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_DIR = Path("genki4k/files")
LABELS_PATH = Path("genki4k/labels.txt")
MODEL_PATH = Path("models/face_detection_yunet_2023mar.onnx")

OUTPUT_DIR = Path("processed_data")
PROCESSED_DIR = OUTPUT_DIR / "files"
FAILED_DIR = OUTPUT_DIR / "failed"
LOG_PATH = OUTPUT_DIR / "processing_log.csv"

NUM_IMAGES = 4000
OUTPUT_SIZE = 128
CONF_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3

WIDTH_MARGIN_BOUNDING_BOX = 0.2
HEIGHT_MARGIN_BOUNDING_BOX = 0.2

TARGET_LANDMARKS = np.array([  # for face alignment (standard points)
    [40, 48],  # right eye
    [88, 48],  # left eye
    [64, 72],  # nose
    [44, 96],
    [84, 96]
], dtype=np.float32)


def load_labels():
    labels = np.loadtxt(LABELS_PATH)

    if labels.shape != (NUM_IMAGES, 4):
        raise ValueError(f"Unexpected labels shape: {labels.shape}")

    df = pd.DataFrame(labels, columns=["smile", "yaw", "pitch", "roll"])
    df.insert(0, "image_id", range(1, NUM_IMAGES + 1))
    df["filename"] = df["image_id"].apply(lambda x: f"file{x:04d}.jpg")

    return df


def initialize_detector():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YuNet model not found: {MODEL_PATH}")

    try:
        cuda_available = cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        cuda_available = False

    if cuda_available:
        backend = cv2.dnn.DNN_BACKEND_CUDA
        target = cv2.dnn.DNN_TARGET_CUDA
    else:
        backend = cv2.dnn.DNN_BACKEND_OPENCV
        target = cv2.dnn.DNN_TARGET_CPU

    try:
        detector = cv2.FaceDetectorYN.create(
            str(MODEL_PATH), "", (320, 320),
            CONF_THRESHOLD, NMS_THRESHOLD, 5000,
            backend, target
        )
        print("YuNet backend:", "CUDA" if cuda_available else "CPU")

    except cv2.error:
        print("CUDA initialization failed. Using CPU.")
        detector = cv2.FaceDetectorYN.create(
            str(MODEL_PATH), "", (320, 320),
            CONF_THRESHOLD, NMS_THRESHOLD, 5000
        )

    return detector


def detect_face(image, detector):
    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        return None, 0

    # select largest face
    areas = faces[:, 2] * faces[:, 3]  # width of face * height of face
    face = faces[np.argmax(areas)]  # choosing face with largest area

    return face, len(faces)


def crop_face(image, face):
    x, y, w, h = map(int, face[:4])

    margin_x = int(w * WIDTH_MARGIN_BOUNDING_BOX)
    margin_y = int(h * HEIGHT_MARGIN_BOUNDING_BOX)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(image.shape[1], x + w + margin_x)
    y2 = min(image.shape[0], y + h + margin_y)

    cropped = image[y1:y2, x1:x2]

    landmarks = face[4:14].reshape(5, 2).astype(np.float32)
    landmarks[:, 0] -= x1
    landmarks[:, 1] -= y1

    return cropped, landmarks


def align_face(cropped, landmarks):
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks,
        TARGET_LANDMARKS,
        method=cv2.LMEDS
    )

    if matrix is None:
        return None

    aligned = cv2.warpAffine(
        cropped,
        matrix,
        (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    return aligned


def save_results(results):
    results_df = pd.DataFrame(results)
    results_df.to_csv(LOG_PATH, index=False)

    print("\nProcessing completed!")
    print(results_df["status"].value_counts())
    print(f"\nProcessed images: {len(list(PROCESSED_DIR.glob('*.jpg')))}")
    print(f"Failed images: {len(list(FAILED_DIR.glob('*.jpg')))}")
    print(f"Log saved to: {LOG_PATH}")


def create_splits():
    labels = load_labels()
    log = pd.read_csv(LOG_PATH)

    successful_files = log[log["status"] == "success"][["filename"]]
    df = labels.merge(successful_files, on="filename", how="inner")

    df = df[df["filename"].apply(lambda name: (PROCESSED_DIR / name).is_file())].copy()
    df["smile"] = df["smile"].astype(int)

    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, shuffle=True, stratify=df["smile"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, shuffle=True, stratify=temp_df["smile"])

    split_dir = OUTPUT_DIR / "splits"
    split_dir.mkdir(exist_ok=True)

    columns = ["image_id", "filename", "smile", "yaw", "pitch", "roll"]

    train_df[columns].to_csv(split_dir / "train.csv", index=False)
    val_df[columns].to_csv(split_dir / "validation.csv", index=False)
    test_df[columns].to_csv(split_dir / "test.csv", index=False)

    for name, data in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        print(f"\n{name}: {len(data)} images")
        print(data["smile"].value_counts().sort_index())


def preprocess():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_labels()
    detector = initialize_detector()
    results = []

    for image_id in range(1, NUM_IMAGES + 1):
        filename = f"file{image_id:04d}.jpg"
        image_path = IMAGE_DIR / filename

        row = df.iloc[image_id - 1].to_dict()
        result = {
            **row,
            "status": "failed",
            "face_count": 0,
            "confidence": np.nan,
        }

        image = cv2.imread(str(image_path))

        if image is None:
            result["status"] = "missing_image"
            results.append(result)
            continue

        face, face_count = detect_face(image, detector)
        result["face_count"] = face_count

        if face is None:
            shutil.copy2(image_path, FAILED_DIR / filename)
            result["status"] = "failed"
            results.append(result)
            continue

        result["confidence"] = float(face[14])

        cropped, landmarks = crop_face(image, face)
        aligned_face = align_face(cropped, landmarks)

        if aligned_face is None:
            shutil.copy2(image_path, FAILED_DIR / filename)
            result["status"] = "alignment_failed"
            results.append(result)
            continue

        # saving aligned face
        output_path = PROCESSED_DIR / filename

        success = cv2.imwrite(
            str(output_path),
            aligned_face,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        result["status"] = "success" if success else "save_failed"
        results.append(result)

        if image_id % 100 == 0:
            print(f"Processed: {image_id}/{NUM_IMAGES}")

    save_results(results)


if __name__ == "__main__":
    preprocess()
    create_splits()
