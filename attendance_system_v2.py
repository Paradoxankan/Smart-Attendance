import cv2
import sqlite3
import numpy as np
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DETECTION_MODEL = os.path.join(
    BASE_DIR,
    "face_detection_yunet_2023mar.onnx"
)

RECOGNITION_MODEL = os.path.join(
    BASE_DIR,
    "face_recognition_sface_2021dec.onnx"
)

DATABASE = os.path.join(
    BASE_DIR,
    "attendance.db"
)

COSINE_THRESHOLD = 0.363

# How far a face must move across the line
# before we consider it a real crossing.
CROSSING_MARGIN = 60


# ==================================================
# DATABASE
# ==================================================

def setup_database():

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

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
# LOAD STUDENTS
# ==================================================

def load_students():

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            students.student_id,
            students.name,
            face_embeddings.embedding
        FROM students
        JOIN face_embeddings
        ON students.student_id = face_embeddings.student_id
    """)

    rows = cursor.fetchall()

    conn.close()

    students = []

    for student_id, name, embedding_blob in rows:

        embedding = np.frombuffer(
            embedding_blob,
            dtype=np.float32
        ).reshape(1, -1)

        students.append({
            "student_id": student_id,
            "name": name,
            "embedding": embedding
        })

    return students


# ==================================================
# FACE RECOGNITION
# ==================================================

def recognize_face(
    face_embedding,
    students,
    recognizer
):

    best_student = None
    best_score = -1

    for student in students:

        score = recognizer.match(
            face_embedding,
            student["embedding"],
            cv2.FaceRecognizerSF_FR_COSINE
        )

        if score > best_score:

            best_score = score
            best_student = student

    if best_score >= COSINE_THRESHOLD:

        return best_student, best_score

    return None, best_score


# ==================================================
# RECORD IN
# ==================================================

def record_in(student_id):

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    in_time = now.strftime("%H:%M:%S")

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    # Check whether the student is already inside.
    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE student_id = ?
        AND date = ?
        AND out_time IS NULL
    """, (student_id, date))

    existing = cursor.fetchone()

    if existing:

        conn.close()
        return False

    cursor.execute("""
        INSERT INTO attendance
        (student_id, date, in_time)
        VALUES (?, ?, ?)
    """, (
        student_id,
        date,
        in_time
    ))

    conn.commit()
    conn.close()

    print(
        f"[IN] {student_id} at {in_time}"
    )

    return True


# ==================================================
# RECORD OUT
# ==================================================

def record_out(student_id):

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    out_time = now.strftime("%H:%M:%S")

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, in_time
        FROM attendance
        WHERE student_id = ?
        AND date = ?
        AND out_time IS NULL
        ORDER BY id DESC
        LIMIT 1
    """, (student_id, date))

    record = cursor.fetchone()

    if not record:

        conn.close()

        print(
            f"[OUT IGNORED] {student_id} "
            "has no active IN record."
        )

        return False

    record_id, in_time_string = record

    in_datetime = datetime.strptime(
        f"{date} {in_time_string}",
        "%Y-%m-%d %H:%M:%S"
    )

    duration = int(
        (now - in_datetime).total_seconds()
    )

    cursor.execute("""
        UPDATE attendance
        SET out_time = ?,
            duration_seconds = ?
        WHERE id = ?
    """, (
        out_time,
        duration,
        record_id
    ))

    conn.commit()
    conn.close()

    minutes = duration // 60
    seconds = duration % 60

    print(
        f"[OUT] {student_id} at {out_time} "
        f"| Duration: {minutes}m {seconds}s"
    )

    return True


# ==================================================
# MAIN
# ==================================================

def main():

    setup_database()

    students = load_students()

    if not students:

        print(
            "ERROR: No registered students found."
        )

        return

    print("\n==========================================")
    print("       SMART ATTENDANCE V2")
    print("       DIRECTION BASED SYSTEM")
    print("==========================================")
    print(
        f"Loaded {len(students)} face embeddings."
    )
    print()
    print("LEFT  -> RIGHT = IN")
    print("RIGHT -> LEFT  = OUT")
    print()
    print("Press Q to quit.")
    print("==========================================\n")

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

        print(
            "ERROR: Could not access camera."
        )

        return

    # ------------------------------------------------
    # Student tracking information
    #
    # student_id:
    # {
    #     "previous_x": ...,
    #     "side": "LEFT" or "RIGHT"
    # }
    # ------------------------------------------------

    tracking = {}

    while True:

        success, frame = camera.read()

        if not success:

            print(
                "ERROR: Could not read camera."
            )

            break

        height, width = frame.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        # Virtual doorway line
        line_x = width // 2

        # Crossing zones
        left_boundary = line_x - CROSSING_MARGIN
        right_boundary = line_x + CROSSING_MARGIN

        # --------------------------------------------
        # DRAW VIRTUAL DOORWAY
        # --------------------------------------------

        cv2.line(
            frame,
            (line_x, 0),
            (line_x, height),
            (255, 255, 255),
            3
        )

        cv2.putText(
            frame,
            "OUTSIDE",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "INSIDE",
            (width - 130, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        # --------------------------------------------
        # DETECT FACES
        # --------------------------------------------

        _, faces = detector.detect(frame)

        if faces is not None:

            for face in faces:

                x, y, w, h = face[:4].astype(int)

                # Center of face
                center_x = x + (w // 2)
                center_y = y + (h // 2)

                # ------------------------------------
                # GENERATE FACE EMBEDDING
                # ------------------------------------

                aligned_face = recognizer.alignCrop(
                    frame,
                    face
                )

                face_embedding = recognizer.feature(
                    aligned_face
                )

                student, score = recognize_face(
                    face_embedding,
                    students,
                    recognizer
                )

                # ------------------------------------
                # UNKNOWN FACE
                # ------------------------------------

                if student is None:

                    color = (0, 0, 255)
                    label = "Unknown"

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2
                    )

                    continue

                # ------------------------------------
                # RECOGNIZED STUDENT
                # ------------------------------------

                student_id = student["student_id"]
                name = student["name"]

                color = (0, 255, 0)

                label = (
                    f"{name} ({student_id})"
                )

                # ------------------------------------
                # DETERMINE CURRENT SIDE
                # ------------------------------------

                if center_x < left_boundary:

                    current_side = "LEFT"

                elif center_x > right_boundary:

                    current_side = "RIGHT"

                else:

                    current_side = "CENTER"

                # ------------------------------------
                # FIRST TIME TRACKING STUDENT
                # ------------------------------------

                if student_id not in tracking:

                    tracking[student_id] = {
                        "previous_x": center_x,
                        "side": current_side
                    }

                else:

                    previous_x = tracking[
                        student_id
                    ]["previous_x"]

                    previous_side = tracking[
                        student_id
                    ]["side"]

                    # --------------------------------
                    # LEFT -> RIGHT
                    # --------------------------------

                    if (
                        previous_side == "LEFT"
                        and
                        current_side == "RIGHT"
                    ):

                        print(
                            f"{name} crossed "
                            "LEFT -> RIGHT"
                        )

                        record_in(
                            student_id
                        )

                        tracking[
                            student_id
                        ]["side"] = "RIGHT"

                    # --------------------------------
                    # RIGHT -> LEFT
                    # --------------------------------

                    elif (
                        previous_side == "RIGHT"
                        and
                        current_side == "LEFT"
                    ):

                        print(
                            f"{name} crossed "
                            "RIGHT -> LEFT"
                        )

                        record_out(
                            student_id
                        )

                        tracking[
                            student_id
                        ]["side"] = "LEFT"

                    # --------------------------------
                    # UPDATE SIDE
                    # --------------------------------

                    elif current_side != "CENTER":

                        tracking[
                            student_id
                        ]["side"] = current_side

                    tracking[
                        student_id
                    ]["previous_x"] = center_x

                # ------------------------------------
                # DRAW FACE
                # ------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    5,
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Score: {score:.3f}",
                    (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        # --------------------------------------------
        # SHOW CAMERA
        # --------------------------------------------

        cv2.imshow(
            "Smart Attendance V2",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break

    camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":

    main()