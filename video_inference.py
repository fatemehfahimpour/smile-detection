import cv2
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from resnet18_model import build_model

MODEL_NAME = "resnet18"
MODEL_MODE = "full_fine_tuning"  # Change based on your evaluation results
PRETRAINED = True

CHECKPOINT_PATH = Path(f"checkpoints/{MODEL_NAME}_{MODEL_MODE}_best.pth")
YUNET_MODEL_PATH = Path("models/face_detection_yunet_2023mar.onnx")

INPUT_VIDEO = Path("video/input.mp4")
OUTPUT_VIDEO = Path("video_results/output.mp4")

USE_WEBCAM = False
WEBCAM_ID = 0

OUTPUT_SIZE = 128
CONF_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3

WIDTH_MARGIN_BOUNDING_BOX = 0.2
HEIGHT_MARGIN_BOUNDING_BOX = 0.2

THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_LANDMARKS = np.array([
    [40, 48],
    [88, 48],
    [64, 72],
    [44, 96],
    [84, 96]
], dtype=np.float32)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# Load YuNet
def initialize_detector():
    if not YUNET_MODEL_PATH.exists():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL_PATH}")

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL_PATH),
        "",
        (320, 320),
        CONF_THRESHOLD,
        NMS_THRESHOLD,
        5000
    )

    return detector


# Load Trained Model
def load_smile_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    model = build_model(mode=MODEL_MODE, pretrained=PRETRAINED)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    threshold = checkpoint.get("threshold", THRESHOLD)

    print(f"Loaded model: {MODEL_NAME}")
    print(f"Training mode: {MODEL_MODE}")
    print(f"Device: {DEVICE}")
    print(f"Threshold: {threshold}")

    return model, threshold


# Detect Largest Face
def detect_face(frame, detector):
    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        return None

    largest_face = max(faces, key=lambda face: face[2] * face[3])

    return largest_face

# Crop Face
def crop_face(frame, face):
    x, y, w, h = face[:4].astype(int)

    margin_x = int(w * WIDTH_MARGIN_BOUNDING_BOX)
    margin_y = int(h * HEIGHT_MARGIN_BOUNDING_BOX)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(frame.shape[1], x + w + margin_x)
    y2 = min(frame.shape[0], y + h + margin_y)

    cropped = frame[y1:y2, x1:x2]

    if cropped.size == 0:
        return None, None

    landmarks = face[4:14].reshape(5, 2).astype(np.float32)

    landmarks[:, 0] -= x1
    landmarks[:, 1] -= y1

    return cropped, landmarks

# Face Alignment
def align_face(cropped, landmarks):
    transform_matrix, _ = cv2.estimateAffinePartial2D(
        landmarks,
        TARGET_LANDMARKS,
        method=cv2.LMEDS
    )

    if transform_matrix is None:
        return None

    aligned = cv2.warpAffine(
        cropped,
        transform_matrix,
        (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    return aligned

# Smile Prediction
def predict_smile(aligned_face, model, threshold):
    rgb_image = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)

    image_tensor = INFERENCE_TRANSFORM(rgb_image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(image_tensor)
        probability = torch.sigmoid(logits).item()

    prediction = int(probability >= threshold)

    return prediction, probability

def draw_prediction(frame, face, prediction, probability):
    x, y, w, h = face[:4].astype(int)

    if prediction == 1:
        emoji = "😊"
        label = f"Smile {probability:.2f}"
        color = (0, 220, 0)
    else:
        emoji = "😐"
        label = f"Non-Smile {probability:.2f}"
        color = (0, 140, 255)

    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        color,
        2
    )

    text = f"{emoji} {label}"
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/seguiemj.ttf", 28)
    except OSError:
        font = ImageFont.load_default()

    text_y = max(0, y - 38)

    draw.text(
        (x, text_y),
        text,
        font=font,
        fill=(color[2], color[1], color[0])
    )

    frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    return frame


def process_video():
    detector = initialize_detector()
    model, threshold = load_smile_model()

    if USE_WEBCAM:
        cap = cv2.VideoCapture(WEBCAM_ID)
    else:
        if not INPUT_VIDEO.exists():
            raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")

        cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Could not open video source.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    frame_count = 0

    print("Processing started. Press Q to stop.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        face = detect_face(frame, detector)

        if face is not None:
            cropped, landmarks = crop_face(frame, face)

            if cropped is not None:
                aligned = align_face(cropped, landmarks)

                if aligned is not None:
                    prediction, probability = predict_smile(
                        aligned,
                        model,
                        threshold
                    )

                    frame = draw_prediction(
                        frame,
                        face,
                        prediction,
                        probability
                    )

        writer.write(frame)

        cv2.imshow("Smile Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if frame_count % 100 == 0:
            print(f"Processed frames: {frame_count}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\nProcessing completed.")
    print(f"Output saved to: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    process_video()












