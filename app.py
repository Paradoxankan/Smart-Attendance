from flask import Flask, render_template, request, redirect, url_for, Response, send_file
import subprocess
import sys
import sqlite3
import csv
import io
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)

DATABASE = "attendance.db"


def get_database_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/")
def dashboard():

    conn = get_database_connection()

    today = datetime.now().strftime("%Y-%m-%d")

    students = conn.execute("""
        SELECT student_id, name
        FROM students
        ORDER BY name
    """).fetchall()

    attendance = conn.execute("""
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
        ORDER BY attendance.in_time
    """, (today,)).fetchall()

    total_students = len(students)

    present_students = len(
        set(row["student_id"] for row in attendance)
    )

    currently_inside = sum(
        1
        for row in attendance
        if row["out_time"] is None
    )

    absent_students = total_students - present_students

    conn.close()

    return render_template(
        "dashboard.html",
        students=students,
        attendance=attendance,
        total_students=total_students,
        present_students=present_students,
        absent_students=absent_students,
        currently_inside=currently_inside,
        today=today
    )


# ==================================================
# ATTENDANCE HISTORY
# ==================================================

@app.route("/attendance")
def attendance_history():

    selected_date = request.args.get(
        "date",
        datetime.now().strftime("%Y-%m-%d")
    )

    conn = get_database_connection()

    attendance = conn.execute("""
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
    """, (selected_date,)).fetchall()

    conn.close()

    return render_template(
        "attendance.html",
        attendance=attendance,
        selected_date=selected_date
    )

# ==================================================
# EXPORT ATTENDANCE AS CSV
# ==================================================

@app.route("/export/csv")
def export_csv():

    selected_date = request.args.get(
        "date",
        datetime.now().strftime("%Y-%m-%d")
    )

    conn = get_database_connection()

    attendance = conn.execute("""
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
    """, (selected_date,)).fetchall()

    conn.close()

    output = io.StringIO()

    writer = csv.writer(output)

    # CSV header
    writer.writerow([
        "Student ID",
        "Name",
        "Date",
        "In Time",
        "Out Time",
        "Duration"
    ])

    # Attendance records
    for row in attendance:

        duration = row["duration_seconds"] or 0

        hours = duration // 3600
        minutes = (duration % 3600) // 60
        seconds = duration % 60

        duration_text = f"{hours}h {minutes}m {seconds}s"

        writer.writerow([
            row["student_id"],
            row["name"],
            row["date"],
            row["in_time"],
            row["out_time"] or "Still Inside",
            duration_text
        ])

    response = Response(
        output.getvalue(),
        mimetype="text/csv"
    )

    response.headers["Content-Disposition"] = (
        f"attachment; filename=attendance_{selected_date}.csv"
    )

    return response

# ==================================================
# EXPORT ATTENDANCE AS PDF
# ==================================================

@app.route("/export/pdf")
def export_pdf():

    selected_date = request.args.get(
        "date",
        datetime.now().strftime("%Y-%m-%d")
    )

    conn = get_database_connection()

    attendance = conn.execute("""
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
    """, (selected_date,)).fetchall()

    conn.close()

    # Create PDF in memory
    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()

    elements = []

    # Title
    title = Paragraph(
        "Student Attendance Report",
        styles["Title"]
    )

    elements.append(title)

    elements.append(
        Paragraph(
            f"Date: {selected_date}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    # Table header
    table_data = [
        [
            "Student ID",
            "Name",
            "In Time",
            "Out Time",
            "Duration"
        ]
    ]

    # Add attendance records
    for row in attendance:

        duration = row["duration_seconds"] or 0

        hours = duration // 3600
        minutes = (duration % 3600) // 60
        seconds = duration % 60

        duration_text = f"{hours}h {minutes}m {seconds}s"

        table_data.append([
            row["student_id"],
            row["name"],
            row["in_time"],
            row["out_time"] or "Still Inside",
            duration_text
        ])

    # Create table
    table = Table(
        table_data,
        repeatRows=1
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
        ])
    )

    elements.append(table)

    # Build PDF
    document.build(elements)

    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"attendance_{selected_date}.pdf",
        mimetype="application/pdf"
    )

# ==================================================
# STUDENT REPORTS
# ==================================================

@app.route("/reports")
def reports():

    conn = get_database_connection()

    # All students
    students = conn.execute("""
        SELECT student_id, name
        FROM students
        ORDER BY name
    """).fetchall()

    # Number of different dates for which
    # attendance has been recorded
    total_days_result = conn.execute("""
        SELECT COUNT(DISTINCT date)
        FROM attendance
    """).fetchone()

    total_days = total_days_result[0] or 0

    reports = []

    for student in students:

        student_id = student["student_id"]

        # Days this student attended
        attended_days_result = conn.execute("""
            SELECT COUNT(DISTINCT date)
            FROM attendance
            WHERE student_id = ?
        """, (student_id,)).fetchone()

        attended_days = attended_days_result[0] or 0

        # Total time spent in class
        duration_result = conn.execute("""
            SELECT COALESCE(
                SUM(duration_seconds), 0
            )
            FROM attendance
            WHERE student_id = ?
        """, (student_id,)).fetchone()

        total_duration = duration_result[0] or 0

        # Number of attendance sessions
        sessions_result = conn.execute("""
            SELECT COUNT(*)
            FROM attendance
            WHERE student_id = ?
        """, (student_id,)).fetchone()

        total_sessions = sessions_result[0] or 0

        # Attendance percentage
        if total_days > 0:
            percentage = (
                attended_days / total_days
            ) * 100
        else:
            percentage = 0

        reports.append({
            "student_id": student_id,
            "name": student["name"],
            "attended_days": attended_days,
            "total_days": total_days,
            "percentage": percentage,
            "total_duration": total_duration,
            "total_sessions": total_sessions
        })

    conn.close()

    return render_template(
        "reports.html",
        reports=reports,
        total_days=total_days
    )


# ==================================================
# STUDENT MANAGEMENT
# ==================================================

@app.route("/students")
def students():

    conn = get_database_connection()

    students = conn.execute("""
        SELECT
            student_id,
            name,
            created_at
        FROM students
        ORDER BY name
    """).fetchall()

    conn.close()

    return render_template(
        "students.html",
        students=students
    )


@app.route("/students/add", methods=["GET", "POST"])
def add_student():
    if request.method == "POST":

        student_id = request.form["student_id"].strip()
        name = request.form["name"].strip()

        if not student_id or not name:
            return render_template(
                "register.html",
                error="Student ID and name are required."
            )

        # Check if student ID already exists
        conn = get_database_connection()

        existing = conn.execute(
            "SELECT student_id FROM students WHERE student_id = ?",
            (student_id,)
        ).fetchone()

        conn.close()

        if existing:
            return render_template(
                "register.html",
                error="Student ID already exists."
            )

        # Start face registration program
        subprocess.Popen([
            sys.executable,
            "register_student_web.py",
            student_id,
            name
        ])

        return render_template(
            "registration_started.html",
            student_id=student_id,
            name=name
        )

    return render_template("register.html")

# ==================================================
# EDIT STUDENT
# ==================================================

@app.route(
    "/students/edit/<student_id>",
    methods=["GET", "POST"]
)
def edit_student(student_id):

    conn = get_database_connection()

    student = conn.execute("""
        SELECT student_id, name
        FROM students
        WHERE student_id = ?
    """, (student_id,)).fetchone()

    if student is None:

        conn.close()

        return "Student not found", 404

    if request.method == "POST":

        name = request.form["name"].strip()

        if name:

            conn.execute("""
                UPDATE students
                SET name = ?
                WHERE student_id = ?
            """, (name, student_id))

            conn.commit()

        conn.close()

        return redirect(
            url_for("students")
        )

    conn.close()

    return render_template(
        "edit_student.html",
        student=student
    )


# ==================================================
# DELETE STUDENT
# ==================================================

@app.route(
    "/students/delete/<student_id>",
    methods=["POST"]
)
def delete_student(student_id):

    conn = get_database_connection()

    conn.execute("""
        DELETE FROM face_embeddings
        WHERE student_id = ?
    """, (student_id,))

    conn.execute("""
        DELETE FROM attendance
        WHERE student_id = ?
    """, (student_id,))

    conn.execute("""
        DELETE FROM students
        WHERE student_id = ?
    """, (student_id,))

    conn.commit()
    conn.close()

    return redirect(
        url_for("students")
    )


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )