import cv2
import numpy as np

# -----------------------------
# Model paths
# -----------------------------
DETECTION_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "face_recognition_sface_2021dec.onnx"

# -----------------------------
# Create face detector
# -----------------------------
detector = cv2.FaceDetectorYN.create(
    DETECTION_MODEL,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

# -----------------------------
# Create face recognizer
# -----------------------------
recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

# -----------------------------
# Open camera
# -----------------------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not access camera.")
    exit()

print("SFace recognition test started.")
print("Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        print("ERROR: Could not read camera frame.")
        break

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    # Detect faces
    _, faces = detector.detect(frame)

    if faces is not None:

        for face in faces:

            # Face bounding box
            x, y, w, h = face[:4].astype(int)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Align face for SFace
            aligned_face = recognizer.alignCrop(
                frame,
                face
            )

            # Generate face feature/embedding
            feature = recognizer.feature(
                aligned_face
            )

            # Display information
            cv2.putText(
                frame,
                "Face Recognized",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Embedding: {feature.shape}",
                (x, y + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )

    cv2.imshow(
        "Smart Attendance - SFace Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()