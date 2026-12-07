import os
import sqlite3
import sys
import time
from datetime import datetime

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DETECTION_MODEL = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNITION_MODEL = os.path.join(BASE_DIR, "face_recognition_sface_2021dec.onnx")
DATABASE = os.path.join(BASE_DIR, "attendance.db")

SAMPLES_REQUIRED = 10
CAPTURE_INTERVAL = 3

# Same threshold the attendance camera uses to recognize a face.
# If a new face scores this high against an existing student, the
# camera could confuse the two, so registration is refused.
COSINE_THRESHOLD = 0.363

POSES = [
    "Look STRAIGHT at the camera",
    "Turn your face SLIGHTLY LEFT",
    "Turn your face LEFT",
    "Turn your face SLIGHTLY RIGHT",
    "Turn your face RIGHT",
    "Look SLIGHTLY UP",
    "Look SLIGHTLY DOWN",
    "Look STRAIGHT - natural expression",
    "Look slightly away from camera",
    "Look STRAIGHT at the camera again"
]


# ==================================================
# DATABASE HELPERS
# ==================================================

def student_exists(student_id):

    conn = sqlite3.connect(DATABASE)

    try:
        row = conn.execute(
            "SELECT 1 FROM students WHERE student_id = ?",
            (student_id,)
        ).fetchone()
    finally:
        conn.close()

    return row is not None


def load_existing_embeddings():

    conn = sqlite3.connect(DATABASE)

    try:
        rows = conn.execute("""
            SELECT
                students.student_id,
                students.name,
                face_embeddings.embedding
            FROM students
            JOIN face_embeddings
            ON students.student_id = face_embeddings.student_id
        """).fetchall()
    finally:
        conn.close()

    existing = []

    for student_id, name, blob in rows:

        embedding = np.frombuffer(
            blob,
            dtype=np.float32
        ).reshape(1, -1)

        existing.append((student_id, name, embedding))

    return existing


def find_duplicate(embedding, existing, recognizer):
    """Return (student_id, name, score) of the best match at or above
    the threshold, or None if this face is not registered yet."""

    best = None

    for student_id, name, stored in existing:

        score = recognizer.match(
            embedding,
            stored,
            cv2.FaceRecognizerSF_FR_COSINE
        )

        if score >= COSINE_THRESHOLD and (
            best is None or score > best[2]
        ):
            best = (student_id, name, score)

    return best


def save_registration(student_id, name, embedding_blobs):
    """Save the student and ALL embeddings in one transaction.
    If anything fails, nothing is saved."""

    conn = sqlite3.connect(DATABASE)

    try:
        with conn:
            conn.execute(
                """
                INSERT INTO students (student_id, name, created_at)
                VALUES (?, ?, ?)
                """,
                (student_id, name, datetime.now().isoformat())
            )

            conn.executemany(
                """
                INSERT INTO face_embeddings (student_id, embedding)
                VALUES (?, ?)
                """,
                [(student_id, blob) for blob in embedding_blobs]
            )
    finally:
        conn.close()


# ==================================================
# ON-SCREEN NOTICE
# ==================================================

def show_notice(frame, lines, color, seconds):

    notice = frame.copy()

    y = 60

    for line in lines:

        cv2.putText(
            notice,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        y += 40

    cv2.imshow("Student Registration", notice)
    cv2.waitKey(int(seconds * 1000))


# ==================================================
# MAIN
# ==================================================

def main():

    if len(sys.argv) < 3:
        print("ERROR: Student ID and name were not provided.")
        return

    student_id = sys.argv[1].strip()
    name = sys.argv[2].strip()

    print("\n==========================================")
    print("       WEB STUDENT REGISTRATION")
    print("==========================================")
    print(f"Student ID : {student_id}")
    print(f"Name       : {name}")
    print("==========================================")

    if student_exists(student_id):
        print("ERROR: This student ID is already registered.")
        print("Nothing was changed.")
        return

    existing = load_existing_embeddings()

    detector = cv2.FaceDetectorYN.create(
        DETECTION_MODEL,
        "",
        (320, 320),
        0.9,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF.create(
        RECOGNITION_MODEL,
        ""
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access camera.")
        return

    print("\nCamera registration started.")
    print("Press Q to cancel.")

    # Samples are kept in memory. Nothing touches the database
    # until all of them are captured and verified.
    embedding_blobs = []
    outcome = "cancelled"
    next_capture_time = time.time() + 2

    try:

        while len(embedding_blobs) < SAMPLES_REQUIRED:

            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read camera.")
                outcome = "camera_error"
                break

            height, width = frame.shape[:2]

            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            status = "Position your face"
            status_color = (0, 255, 255)

            if faces is not None and len(faces) == 1:

                face = faces[0]

                x, y, w, h = face[:4].astype(int)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                remaining = next_capture_time - time.time()

                if remaining > 0:

                    status = f"Hold position... {remaining:.1f}s"

                else:

                    aligned_face = recognizer.alignCrop(frame, face)
                    embedding = recognizer.feature(aligned_face)

                    duplicate = find_duplicate(
                        embedding,
                        existing,
                        recognizer
                    )

                    if duplicate:

                        dup_id, dup_name, dup_score = duplicate

                        print(
                            "\nERROR: This face is already registered as "
                            f"{dup_name} ({dup_id}) "
                            f"[score {dup_score:.3f}]."
                        )
                        print("Nothing was saved.")

                        show_notice(
                            frame,
                            [
                                "Registration stopped",
                                "This face is already registered:",
                                f"{dup_name} ({dup_id})"
                            ],
                            (0, 0, 255),
                            4
                        )

                        outcome = "duplicate"
                        break

                    embedding_blobs.append(
                        embedding.astype(np.float32).tobytes()
                    )

                    print(
                        f"Captured sample "
                        f"{len(embedding_blobs)}/{SAMPLES_REQUIRED}"
                    )

                    next_capture_time = time.time() + CAPTURE_INTERVAL

                    status = (
                        f"Captured {len(embedding_blobs)}/"
                        f"{SAMPLES_REQUIRED}"
                    )
                    status_color = (0, 255, 0)

            elif faces is not None and len(faces) > 1:

                status = "Only ONE person should be visible"
                status_color = (0, 0, 255)

            else:

                status = "No face detected"
                status_color = (0, 0, 255)

            pose = POSES[
                min(len(embedding_blobs), len(POSES) - 1)
            ]

            cv2.putText(
                frame, pose, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

            cv2.putText(
                frame, status, (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2
            )

            cv2.putText(
                frame,
                f"Samples: {len(embedding_blobs)}/{SAMPLES_REQUIRED}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

            cv2.putText(
                frame, "Press Q to cancel", (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

            cv2.imshow("Student Registration", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                outcome = "cancelled"
                break

        else:
            # Loop finished without break: all samples captured.
            outcome = "complete"

        if outcome == "complete":

            try:

                save_registration(student_id, name, embedding_blobs)

            except sqlite3.IntegrityError:

                print(
                    "\nERROR: This student ID was registered by someone "
                    "else while the camera was running."
                )
                print("Nothing was saved.")

                show_notice(
                    frame,
                    ["Student ID already exists", "Nothing was saved."],
                    (0, 0, 255),
                    3
                )

                outcome = "id_conflict"

            else:

                print("\n==========================================")
                print("       REGISTRATION SUCCESSFUL")
                print("==========================================")
                print(f"Student ID : {student_id}")
                print(f"Name       : {name}")
                print(f"Samples    : {len(embedding_blobs)}")
                print("==========================================")

                show_notice(
                    frame,
                    ["Registration successful", f"{name} ({student_id})"],
                    (0, 255, 0),
                    2
                )

    finally:

        camera.release()
        cv2.destroyAllWindows()

    if outcome == "cancelled":
        print("\nRegistration cancelled. Nothing was saved.")

    elif outcome == "camera_error":
        print("\nRegistration stopped. Nothing was saved.")


if __name__ == "__main__":

    main()