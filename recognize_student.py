import cv2
import sqlite3
import numpy as np

DETECTION_MODEL = "face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = "face_recognition_sface_2021dec.onnx"
DATABASE = "attendance.db"

# SFace cosine similarity threshold
# Higher = stricter recognition
COSINE_THRESHOLD = 0.363


def load_students():
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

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
    connection.close()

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


def recognize_face(face_embedding, students, recognizer):
    best_match = None
    best_score = -1

    for student in students:
        score = recognizer.match(
            face_embedding,
            student["embedding"],
            cv2.FaceRecognizerSF_FR_COSINE
        )

        if score > best_score:
            best_score = score
            best_match = student

    if best_score >= COSINE_THRESHOLD:
        return best_match, best_score

    return None, best_score


def main():

    print("\n===================================")
    print("       FACE RECOGNITION TEST")
    print("===================================\n")

    students = load_students()

    if not students:
        print("ERROR: No registered students found.")
        print("Please run register_student.py first.")
        return

    print(f"Loaded {len(students)} face embeddings.")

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

    print("Camera started.")
    print("Look at the camera.")
    print("Press Q to quit.\n")

    while True:

        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read camera.")
            break

        height, width = frame.shape[:2]

        detector.setInputSize((width, height))

        _, faces = detector.detect(frame)

        if faces is not None:

            for face in faces:

                x, y, w, h = face[:4].astype(int)

                # Keep coordinates inside the image
                x = max(0, x)
                y = max(0, y)
                w = min(w, width - x)
                h = min(h, height - y)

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

                    label = (
                        f"{student['name']} "
                        f"({student['student_id']})"
                    )

                    color = (0, 255, 0)

                else:

                    label = "Unknown"

                    color = (0, 0, 255)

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
                    f"Similarity: {score:.3f}",
                    (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        cv2.imshow(
            "Smart Attendance - Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()