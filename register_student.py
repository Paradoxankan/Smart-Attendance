import cv2
import sqlite3
import numpy as np
import time
from datetime import datetime


DETECTION_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "face_recognition_sface_2021dec.onnx"
DATABASE = "attendance.db"

SAMPLES_REQUIRED = 10
CAPTURE_INTERVAL = 3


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
# DATABASE SETUP
# ==================================================

def setup_database():

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            embedding BLOB NOT NULL,
            FOREIGN KEY(student_id)
            REFERENCES students(student_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            date TEXT NOT NULL,
            in_time TEXT NOT NULL,
            out_time TEXT,
            duration_seconds INTEGER
        )
    """)

    conn.commit()
    conn.close()


# ==================================================
# CHECK STUDENT
# ==================================================

def student_exists(student_id):

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT student_id FROM students WHERE student_id = ?",
        (student_id,)
    )

    result = cursor.fetchone()

    conn.close()

    return result is not None


# ==================================================
# DELETE REGISTRATION
# ==================================================

def delete_registration(student_id):

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    # Delete embeddings first
    cursor.execute("""
        DELETE FROM face_embeddings
        WHERE student_id = ?
    """, (student_id,))

    # Delete student
    cursor.execute("""
        DELETE FROM students
        WHERE student_id = ?
    """, (student_id,))

    conn.commit()
    conn.close()


# ==================================================
# SAVE EMBEDDING
# ==================================================

def save_embedding(
    cursor,
    student_id,
    embedding
):

    embedding_bytes = (
        embedding
        .astype(np.float32)
        .tobytes()
    )

    cursor.execute("""
        INSERT INTO face_embeddings
        (student_id, embedding)
        VALUES (?, ?)
    """, (
        student_id,
        embedding_bytes
    ))


# ==================================================
# REGISTER STUDENT
# ==================================================

def register_student():

    print("\n==========================================")
    print("          STUDENT REGISTRATION")
    print("==========================================")

    student_id = input(
        "Enter Student ID: "
    ).strip()

    name = input(
        "Enter Student Name: "
    ).strip()

    if not student_id or not name:

        print(
            "\nERROR: Student ID and name are required."
        )

        return

    if student_exists(student_id):

        print(
            "\nERROR: Student ID already exists."
        )

        return

    # ------------------------------------------
    # CREATE TEMPORARY DATABASE RECORD
    # ------------------------------------------

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO students
        (student_id, name, created_at)
        VALUES (?, ?, ?)
    """, (
        student_id,
        name,
        datetime.now().isoformat()
    ))

    conn.commit()

    # ------------------------------------------
    # LOAD MODELS
    # ------------------------------------------

    print("\nLoading face recognition models...")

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

    # ------------------------------------------
    # CAMERA
    # ------------------------------------------

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print(
            "\nERROR: Could not access camera."
        )

        conn.close()
        delete_registration(student_id)

        return

    print("\n==========================================")
    print("             FACE CAPTURE")
    print("==========================================")

    print("10 samples will be captured.")
    print("There will be a 3-second gap between samples.")
    print("Follow the pose displayed on screen.")
    print("Only ONE face should be visible.")
    print("Press Q to cancel.")
    print("==========================================\n")

    samples = 0

    current_pose = 0

    next_capture_time = time.time() + 2

    registration_success = False

    while samples < SAMPLES_REQUIRED:

        success, frame = camera.read()

        if not success:

            print(
                "\nERROR: Could not read camera."
            )

            break

        height, width = frame.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        _, faces = detector.detect(frame)

        status = "Position your face"
        status_color = (0, 255, 255)

        # --------------------------------------
        # ONE FACE DETECTED
        # --------------------------------------

        if faces is not None and len(faces) == 1:

            face = faces[0]

            x, y, w, h = (
                face[:4].astype(int)
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            current_time = time.time()

            remaining = (
                next_capture_time
                - current_time
            )

            if remaining > 0:

                status = (
                    f"Hold position... "
                    f"{remaining:.1f}s"
                )

            else:

                # ----------------------------------
                # CAPTURE EMBEDDING
                # ----------------------------------

                aligned_face = (
                    recognizer.alignCrop(
                        frame,
                        face
                    )
                )

                embedding = (
                    recognizer.feature(
                        aligned_face
                    )
                )

                save_embedding(
                    cursor,
                    student_id,
                    embedding
                )

                conn.commit()

                samples += 1

                print(
                    f"Captured sample "
                    f"{samples}/{SAMPLES_REQUIRED}"
                )

                current_pose += 1

                if current_pose >= len(POSES):

                    current_pose = len(POSES) - 1

                next_capture_time = (
                    time.time()
                    + CAPTURE_INTERVAL
                )

                status = (
                    f"Captured {samples}/"
                    f"{SAMPLES_REQUIRED}"
                )

                status_color = (0, 255, 0)

        # --------------------------------------
        # MULTIPLE FACES
        # --------------------------------------

        elif faces is not None and len(faces) > 1:

            status = (
                "Only ONE person should be visible"
            )

            status_color = (0, 0, 255)

        # --------------------------------------
        # NO FACE
        # --------------------------------------

        else:

            status = "No face detected"

            status_color = (0, 0, 255)

        # --------------------------------------
        # DISPLAY POSE
        # --------------------------------------

        pose_text = POSES[
            min(
                current_pose,
                len(POSES) - 1
            )
        ]

        cv2.putText(
            frame,
            pose_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.putText(
            frame,
            f"Samples: {samples}/{SAMPLES_REQUIRED}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press Q to cancel",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Student Registration",
            frame
        )

        # --------------------------------------
        # CANCEL
        # --------------------------------------

        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("\nRegistration cancelled.")

            break

    # ------------------------------------------
    # CLEANUP CAMERA
    # ------------------------------------------

    camera.release()
    cv2.destroyAllWindows()

    # ------------------------------------------
    # SUCCESS
    # ------------------------------------------

    if samples == SAMPLES_REQUIRED:

        registration_success = True

        conn.commit()
        conn.close()

        print("\n==========================================")
        print("       REGISTRATION SUCCESSFUL! ✓")
        print("==========================================")
        print(f"Student ID : {student_id}")
        print(f"Name       : {name}")
        print(f"Samples    : {samples}")
        print("==========================================\n")

    # ------------------------------------------
    # CANCELLED / FAILED
    # ------------------------------------------

    else:

        conn.close()

        delete_registration(student_id)

        print("\n==========================================")
        print("       REGISTRATION CANCELLED")
        print("==========================================")
        print("Temporary student data was removed.")
        print("No incomplete registration remains.")
        print("==========================================\n")


# ==================================================
# START
# ==================================================

if __name__ == "__main__":

    setup_database()

    register_student()