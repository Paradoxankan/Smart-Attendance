
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    flash,
    session
)

import sqlite3
import subprocess
import sys
import csv
import io
import os

from datetime import date
from werkzeug.security import generate_password_hash, check_password_hash

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from dotenv import load_dotenv

load_dotenv(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".env"
    )
)


# =========================================================
# CONFIGURATION
# =========================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "smart-attendance-prototype-secret-change-before-deployment"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE = os.path.join(
    BASE_DIR,
    "attendance.db"
)

ADMIN_USERNAME = os.environ.get(
    "ADMIN_USERNAME",
    "Ankan"
)

ADMIN_PASSWORD_HASH = generate_password_hash(
    os.environ.get(
        "ADMIN_PASSWORD",
        "Paradoxankan123"
    )
)


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_database_connection():

    conn = sqlite3.connect(DATABASE)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# =========================================================
# ADMIN AUTHENTICATION
# =========================================================

@app.before_request
def require_admin_login():

    # Login and static resources must remain accessible
    if request.endpoint in ("login", "static"):
        return

    # Protect all other routes
    if not session.get("admin_logged_in"):
        return redirect(
            url_for(
                "login",
                next=request.path
            )
        )


@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("admin_logged_in"):
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        if (
            username == ADMIN_USERNAME
            and check_password_hash(
                ADMIN_PASSWORD_HASH,
                password
            )
        ):

            session.clear()

            session["admin_logged_in"] = True
            session["admin_username"] = username

            next_page = request.args.get("next", "/")

            # Prevent external redirects
            if (
                not next_page.startswith("/")
                or next_page.startswith("//")
            ):
                next_page = "/"

            return redirect(next_page)

        flash("Invalid username or password.")

    return render_template("login.html")


@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.")

    return redirect(url_for("login"))


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def dashboard():

    conn = get_database_connection()

    today = date.today().isoformat()

    # Total registered students
    total_students = conn.execute(
        """
        SELECT COUNT(*)
        FROM students
        """
    ).fetchone()[0]

    # Students who attended today
    today_attendance = conn.execute(
        """
        SELECT COUNT(DISTINCT student_id)
        FROM attendance
        WHERE date = ?
        """,
        (today,)
    ).fetchone()[0]

    # Students currently inside
    currently_inside = conn.execute(
        """
        SELECT COUNT(DISTINCT student_id)
        FROM attendance
        WHERE date = ?
        AND out_time IS NULL
        """,
        (today,)
    ).fetchone()[0]

    # Today's attendance records
    attendance_records = conn.execute(
        """
        SELECT
            attendance.student_id,
            students.name,
            attendance.in_time,
            attendance.out_time,
            attendance.duration_seconds

        FROM attendance

        JOIN students
        ON attendance.student_id = students.student_id

        WHERE attendance.date = ?

        ORDER BY attendance.in_time DESC
        """,
        (today,)
    ).fetchall()

    conn.close()

    absent_students = max(
        total_students - today_attendance,
        0
    )

    return render_template(
        "dashboard.html",
        total_students=total_students,
        present_students=today_attendance,
        absent_students=absent_students,
        currently_inside=currently_inside,
        attendance_records=attendance_records,
        today=today
    )


# =========================================================
# ATTENDANCE HISTORY
# IMPORTANT: Preserve attendance_history endpoint name
# =========================================================

@app.route("/attendance")
def attendance_history():

    conn = get_database_connection()

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    records = conn.execute(
        """
        SELECT
            attendance.id,
            attendance.student_id,
            students.name,
            attendance.date,
            attendance.in_time,
            attendance.out_time,
            attendance.duration_seconds

        FROM attendance

        JOIN students
        ON attendance.student_id = students.student_id

        WHERE attendance.date = ?

        ORDER BY attendance.in_time DESC
        """,
        (selected_date,)
    ).fetchall()

    conn.close()

    return render_template(
        "attendance.html",
        attendance=records,        
        selected_date=selected_date
    )

# =========================================================
# REPORTS
# =========================================================

@app.route("/reports")
def reports():

    conn = get_database_connection()

    students = conn.execute(
        """
        SELECT
            students.student_id,
            students.name,

            COUNT(DISTINCT attendance.date)
                AS days_attended,

            COUNT(attendance.id)
                AS total_sessions,

            COALESCE(
                SUM(attendance.duration_seconds),
                0
            ) AS total_duration

        FROM students

        LEFT JOIN attendance
        ON students.student_id = attendance.student_id

        GROUP BY students.student_id

        ORDER BY students.name
        """
    ).fetchall()

    total_recorded_dates = conn.execute(
        """
        SELECT COUNT(DISTINCT date)
        FROM attendance
        """
    ).fetchone()[0]

    conn.close()

    report_data = []

    for student in students:

        days_attended = student["days_attended"]

        if total_recorded_dates > 0:

            percentage = (
                days_attended / total_recorded_dates
            ) * 100

        else:

            percentage = 0

        report_data.append({
            "student_id": student["student_id"],
            "name": student["name"],
            "attended_days": days_attended,
            "total_days": total_recorded_dates,
            "total_sessions": student["total_sessions"],
            "total_duration": student["total_duration"],
            "percentage": round(percentage, 2)
        })

    return render_template(
        "reports.html",
        reports=report_data,
        total_days=total_recorded_dates
    )


# =========================================================
# STUDENT MANAGEMENT
# =========================================================

@app.route("/students")
def students():

    conn = get_database_connection()

    student_records = conn.execute(
        """
        SELECT
            students.student_id,
            students.name,
            students.created_at,

            COUNT(face_embeddings.id)
                AS total_embeddings

        FROM students

        LEFT JOIN face_embeddings
        ON students.student_id = face_embeddings.student_id

        GROUP BY students.student_id

        ORDER BY students.name
        """
    ).fetchall()

    conn.close()

    return render_template(
        "students.html",
        students=student_records
    )


# =========================================================
# ADD STUDENT / WEB REGISTRATION
# =========================================================

@app.route("/students/add", methods=["GET", "POST"])
def add_student():

    if request.method == "POST":

        student_id = request.form.get(
            "student_id", ""
        ).strip()

        name = request.form.get(
            "name", ""
        ).strip()

        if not student_id or not name:

            flash("Student ID and name are required.")

            return redirect(url_for("add_student"))

        conn = get_database_connection()

        existing_student = conn.execute(
            """
            SELECT student_id
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        ).fetchone()

        conn.close()

        if existing_student:

            flash("Student ID already exists.")

            return redirect(url_for("add_student"))

        try:

            subprocess.Popen(
                [
                    sys.executable,
                    os.path.join(BASE_DIR, "register_student_web.py"),
                    student_id,
                    name
                ],
                cwd=BASE_DIR
            )

            return render_template(
                "registration_started.html",
                student_id=student_id,
                name=name
            )

        except Exception as e:

            flash(
                f"Registration could not start: {e}"
            )

            return redirect(url_for("add_student"))

    return render_template("register.html")


# =========================================================
# EDIT STUDENT
# =========================================================

@app.route(
    "/students/edit/<student_id>",
    methods=["GET", "POST"]
)
def edit_student(student_id):

    conn = get_database_connection()

    student = conn.execute(
        """
        SELECT *
        FROM students
        WHERE student_id = ?
        """,
        (student_id,)
    ).fetchone()

    if student is None:

        conn.close()

        flash("Student not found.")

        return redirect(url_for("students"))

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        if not name:

            conn.close()

            flash("Name cannot be empty.")

            return redirect(
                url_for(
                    "edit_student",
                    student_id=student_id
                )
            )

        conn.execute(
            """
            UPDATE students
            SET name = ?
            WHERE student_id = ?
            """,
            (name, student_id)
        )

        conn.commit()
        conn.close()

        flash("Student updated successfully.")

        return redirect(url_for("students"))

    conn.close()

    return render_template(
        "edit_student.html",
        student=student
    )


# =========================================================
# DELETE STUDENT
# =========================================================

@app.route(
    "/students/delete/<student_id>",
    methods=["POST"]
)
def delete_student(student_id):

    conn = get_database_connection()

    conn.execute(
        """
        DELETE FROM face_embeddings
        WHERE student_id = ?
        """,
        (student_id,)
    )

    conn.execute(
        """
        DELETE FROM attendance
        WHERE student_id = ?
        """,
        (student_id,)
    )

    conn.execute(
        """
        DELETE FROM students
        WHERE student_id = ?
        """,
        (student_id,)
    )

    conn.commit()
    conn.close()

    flash("Student deleted successfully.")

    return redirect(url_for("students"))


# =========================================================
# EXPORT ATTENDANCE TO CSV
# =========================================================

@app.route("/export/csv")
def export_csv():

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    conn = get_database_connection()

    records = conn.execute(
        """
        SELECT
            attendance.student_id,
            students.name,
            attendance.date,
            attendance.in_time,
            attendance.out_time,
            attendance.duration_seconds

        FROM attendance

        JOIN students
        ON attendance.student_id = students.student_id

        WHERE attendance.date = ?

        ORDER BY attendance.in_time
        """,
        (selected_date,)
    ).fetchall()

    conn.close()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Student ID",
        "Name",
        "Date",
        "IN Time",
        "OUT Time",
        "Duration (Seconds)"
    ])

    for record in records:

        writer.writerow([
            record["student_id"],
            record["name"],
            record["date"],
            record["in_time"],
            record["out_time"] or "Still Inside",
            record["duration_seconds"] or 0
        ])

    csv_bytes = io.BytesIO(
        output.getvalue().encode("utf-8-sig")
    )

    return send_file(
        csv_bytes,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"attendance_{selected_date}.csv"
    )


# =========================================================
# EXPORT ATTENDANCE TO PDF
# =========================================================

@app.route("/export/pdf")
def export_pdf():

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    conn = get_database_connection()

    records = conn.execute(
        """
        SELECT
            attendance.student_id,
            students.name,
            attendance.date,
            attendance.in_time,
            attendance.out_time,
            attendance.duration_seconds

        FROM attendance

        JOIN students
        ON attendance.student_id = students.student_id

        WHERE attendance.date = ?

        ORDER BY attendance.in_time
        """,
        (selected_date,)
    ).fetchall()

    conn.close()

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "Smart Attendance System",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            f"Attendance Report - {selected_date}",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 15))

    data = [[
        "Student ID",
        "Name",
        "Date",
        "IN Time",
        "OUT Time",
        "Duration"
    ]]

    for record in records:

        duration = record["duration_seconds"] or 0

        formatted_duration = (
            f"{duration // 60} min "
            f"{duration % 60} sec"
        )

        data.append([
            record["student_id"],
            record["name"],
            record["date"],
            record["in_time"],
            record["out_time"] or "Still Inside",
            formatted_duration
        ])

    if len(data) == 1:

        data.append([
            "-",
            "No records found",
            "-",
            "-",
            "-",
            "-"
        ])

    table = Table(
        data,
        repeatRows=1,
        colWidths=[
            100, 150, 90, 80, 100, 100
        ]
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#263238")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#F2F5F7")
                ]
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            )
        ])
    )

    elements.append(table)

    document.build(elements)

    buffer.seek(0)

    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"attendance_{selected_date}.pdf"
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000
    )
