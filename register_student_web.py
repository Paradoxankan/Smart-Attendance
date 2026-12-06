import cv2
import sqlite3
import numpy as np
import time
import sys
import os
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DETECTION_MODEL = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNITION_MODEL = os.path.join(BASE_DIR, "face_recognition_sface_2021dec.onnx")
DATABASE = os.path.join(BASE_DIR, "attendance.db")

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


def delete_registration(student_id):

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM face_embeddings
        WHERE student_id = ?
    """, (student_id,))

    cursor.execute("""
        DELETE FROM students
        WHERE student_id = ?
    """, (student_id,))

    conn.commit()
    conn.close()


def main():

    # ------------------------------------------
    # GET DATA FROM FLASK
    # ------------------------------------------

    if len(sys.argv) < 3:

        print("ERROR: Student ID and name were not provided.")

        return

    student_id = sys.argv[1]
    name = sys.argv[2]

    print("\n==========================================")
    print("       WEB STUDENT REGISTRATION")
    print("==========================================")
    print(f"Student ID : {student_id}")
    print(f"Name       : {name}")
    print("==========================================")

    # ------------------------------------------
    # DATABASE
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
    # MODELS
    # ------------------------------------------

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

        print("ERROR: Could not access camera.")

        conn.close()

        delete_registration(student_id)

        return

    print("\nCamera registration started.")
    print("Press Q to cancel.")

    samples = 0

    current_pose = 0

    next_capture_time = time.time() + 2

    while samples < SAMPLES_REQUIRED:

        success, frame = camera.read()

        if not success:

            print("ERROR: Could not read camera.")

            break

        height, width = frame.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        _, faces = detector.detect(frame)

        status = "Position your face"
        status_color = (0, 255, 255)

        # --------------------------------------
        # ONE FACE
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

            remaining = (
                next_capture_time
                - time.time()
            )

            if remaining > 0:

                status = (
                    f"Hold position... "
                    f"{remaining:.1f}s"
                )

            else:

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

        elif faces is not None and len(faces) > 1:

            status = (
                "Only ONE person should be visible"
            )

            status_color = (0, 0, 255)

        else:

            status = "No face detected"

            status_color = (0, 0, 255)

        # --------------------------------------
        # DISPLAY
        # --------------------------------------

        pose = POSES[
            min(
                current_pose,
                len(POSES) - 1
            )
        ]

        cv2.putText(
            frame,
            pose,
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

        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("\nRegistration cancelled.")

            break

    camera.release()
    cv2.destroyAllWindows()

    # ------------------------------------------
    # SUCCESS
    # ------------------------------------------

    if samples == SAMPLES_REQUIRED:

        conn.commit()
        conn.close()

        print("\n==========================================")
        print("       REGISTRATION SUCCESSFUL")
        print("==========================================")
        print(f"Student ID : {student_id}")
        print(f"Name       : {name}")
        print(f"Samples    : {samples}")
        print("==========================================")

    # ------------------------------------------
    # FAILED / CANCELLED
    # ------------------------------------------

    else:

        conn.close()

        delete_registration(student_id)

        print("\nRegistration cancelled.")
        print("Incomplete data removed.")


if __name__ == "__main__":

    main()