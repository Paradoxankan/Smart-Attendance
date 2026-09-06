import cv2
import sqlite3
import numpy as np
import time
from datetime import datetime

DETECTION_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "face_recognition_sface_2021dec.onnx"
DATABASE = "attendance.db"

COSINE_THRESHOLD = 0.363

# Student must disappear for this long before
# we consider them to have left.
ABSENCE_TIMEOUT = 5

# Prevent repeated attendance events.
EVENT_COOLDOWN = 10


# --------------------------------------------------
# DATABASE SETUP
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD REGISTERED STUDENTS
# --------------------------------------------------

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


# --------------------------------------------------
# RECOGNIZE FACE
# --------------------------------------------------

def recognize_face(face_embedding, students, recognizer):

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


# --------------------------------------------------
# RECORD IN
# --------------------------------------------------

def record_in(student_id):

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    in_time = now.strftime("%H:%M:%S")

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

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
        f"[IN] {student_id} "
        f"at {in_time}"
    )

    return True


# --------------------------------------------------
# RECORD OUT
# --------------------------------------------------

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
        f"[OUT] {student_id} "
        f"at {out_time} "
        f"| Duration: {minutes}m {seconds}s"
    )

    return True


# --------------------------------------------------
# MAIN ATTENDANCE SYSTEM
# --------------------------------------------------

def main():

    setup_database()

    students = load_students()

    if not students:

        print("ERROR: No registered students found.")

        return

    print("\n======================================")
    print("       SMART ATTENDANCE SYSTEM")
    print("======================================")
    print(f"Loaded {len(students)} face embeddings.")
    print("Press Q to quit.")
    print("======================================\n")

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

    # Tracks whether a student is currently visible.
    visible_students = {}

    # Prevents rapid repeated events.
    last_event_time = {}

    while True:

        success, frame = camera.read()

        if not success:

            print("ERROR: Could not read camera.")

            break

        height, width = frame.shape[:2]

        detector.setInputSize(
            (width, height)
        )

        _, faces = detector.detect(frame)

        currently_visible = set()

        if faces is not None:

            for face in faces:

                x, y, w, h = face[:4].astype(int)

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

                if student is not None:

                    student_id = student["student_id"]
                    name = student["name"]

                    currently_visible.add(
                        student_id
                    )

                    color = (0, 255, 0)

                    label = (
                        f"{name} "
                        f"({student_id})"
                    )

                    # First time we see this student.
                    if student_id not in visible_students:

                        current_time = time.time()

                        previous_event = last_event_time.get(
                            student_id,
                            0
                        )

                        if (
                            current_time - previous_event
                            > EVENT_COOLDOWN
                        ):

                            record_in(student_id)

                            last_event_time[
                                student_id
                            ] = current_time

                    visible_students[
                        student_id
                    ] = time.time()

                else:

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

                cv2.putText(
                    frame,
                    f"Score: {score:.3f}",
                    (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        # ------------------------------------------
        # CHECK FOR STUDENTS WHO HAVE LEFT
        # ------------------------------------------

        current_time = time.time()

        students_to_remove = []

        for student_id, last_seen in visible_students.items():

            if (
                student_id not in currently_visible
                and
                current_time - last_seen
                > ABSENCE_TIMEOUT
            ):

                record_out(student_id)

                students_to_remove.append(
                    student_id
                )

        for student_id in students_to_remove:

            del visible_students[
                student_id
            ]

        # ------------------------------------------
        # DISPLAY
        # ------------------------------------------

        cv2.putText(
            frame,
            "SMART ATTENDANCE",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Smart Attendance System",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break

    camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":

    main()