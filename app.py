
from flask import (
    Flask, render_template, request, Response,
    abort, redirect, url_for, flash
)
import pandas as pd
import numpy as np
import sqlite3
import joblib
import os
import json
import csv
import io

from datetime import datetime
from tensorflow.keras.models import load_model


# ==========================================
# 1. FLASK SETTINGS
# ==========================================

app = Flask(__name__)
app.secret_key = "fraud_detection_project_local_key"

app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024

DB_PATH = "database/fraud.db"

os.makedirs("database", exist_ok=True)
os.makedirs("model", exist_ok=True)


# ==========================================
# 2. LOAD TRAINED ANN MODEL
# ==========================================

model = load_model("model/fraud_model.keras")
scaler = joblib.load("model/scaler.pkl")

try:
    with open("model/threshold.json", "r") as file:
        threshold_data = json.load(file)

    FRAUD_THRESHOLD = float(threshold_data["threshold"])

except (FileNotFoundError, KeyError, ValueError):
    FRAUD_THRESHOLD = 0.5

print("ANN model loaded successfully!")
print("Fraud threshold:", FRAUD_THRESHOLD)


# ==========================================
# 3. LOAD MODEL PERFORMANCE
# ==========================================

try:
    with open("model/metrics.json", "r") as file:
        model_metrics = json.load(file)

except (FileNotFoundError, json.JSONDecodeError):
    model_metrics = {
        "accuracy": 0,
        "precision": 0,
        "recall": 0,
        "f1_score": 0,
        "threshold": FRAUD_THRESHOLD,
        "confusion_matrix": [[0, 0], [0, 0]]
    }


# ==========================================
# 4. REQUIRED FEATURES
# ==========================================

FEATURES = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "V7", "V8", "V9", "V10", "V11", "V12",
    "V13", "V14", "V15", "V16", "V17",
    "V18", "V19", "V20", "V21", "V22",
    "V23", "V24", "V25", "V26", "V27",
    "V28", "Amount"
]

CHUNK_SIZE = 10000
MAX_DISPLAY_RESULTS = 100
PER_PAGE = 100


# ==========================================
# 5. DATABASE CONNECTION
# ==========================================

def get_connection():
    return sqlite3.connect(DB_PATH)


# ==========================================
# 6. CREATE DATABASE
# ==========================================

def create_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_time TEXT,
            amount REAL,
            prediction TEXT,
            fraud_probability REAL
        )
    """)

    conn.commit()
    conn.close()

    print("Database connected successfully!")


# ==========================================
# 7. FILE TOO LARGE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return """
    <h1>File Too Large</h1>
    <p>Please upload a CSV file smaller than 300 MB.</p>
    <a href="/">Back to Home</a>
    """, 413


# ==========================================
# 8. HOME PAGE AND FRAUD DETECTION
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    results = []
    error = None
    total_analyzed = 0
    fraud_count = 0
    genuine_count = 0

    if request.method == "POST":

        uploaded_file = request.files.get("file")

        if not uploaded_file or uploaded_file.filename == "":
            error = "Please select a CSV file."

        else:

            conn = None

            try:

                uploaded_file.stream.seek(0)

                header = pd.read_csv(
                    uploaded_file,
                    nrows=0
                )

                missing = [
                    column for column in FEATURES
                    if column not in header.columns
                ]

                if missing:
                    raise ValueError(
                        "CSV is missing required columns: "
                        + ", ".join(missing)
                    )

                uploaded_file.stream.seek(0)

                conn = get_connection()

                for chunk in pd.read_csv(
                    uploaded_file,
                    chunksize=CHUNK_SIZE
                ):

                    if chunk.empty:
                        continue

                    X = chunk[FEATURES].apply(
                        pd.to_numeric,
                        errors="raise"
                    )

                    if not np.isfinite(X.to_numpy()).all():
                        raise ValueError(
                            "CSV contains missing or invalid values."
                        )

                    scaled_data = scaler.transform(X)

                    probabilities = model.predict(
                        scaled_data,
                        verbose=0
                    ).flatten()

                    current_time = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    for i, probability in enumerate(probabilities):

                        probability = float(probability)

                        prediction = (
                            "Fraud"
                            if probability >= FRAUD_THRESHOLD
                            else "Genuine"
                        )

                        amount = float(X.iloc[i]["Amount"])

                        cursor = conn.execute("""
                            INSERT INTO transactions (
                                transaction_time,
                                amount,
                                prediction,
                                fraud_probability
                            )
                            VALUES (?, ?, ?, ?)
                        """, (
                            current_time,
                            amount,
                            prediction,
                            probability
                        ))

                        transaction_id = cursor.lastrowid

                        total_analyzed += 1

                        if prediction == "Fraud":
                            fraud_count += 1
                        else:
                            genuine_count += 1

                        if len(results) < MAX_DISPLAY_RESULTS:

                            results.append({
                                "transaction_id": transaction_id,
                                "amount": amount,
                                "prediction": prediction,
                                "probability": round(
                                    probability * 100, 2
                                )
                            })

                    conn.commit()

                if total_analyzed == 0:
                    error = "The uploaded CSV contains no transactions."

            except pd.errors.EmptyDataError:
                error = "The uploaded CSV file is empty."

            except Exception as e:
                error = f"Unable to process CSV: {e}"

            finally:
                if conn is not None:
                    conn.close()

    return render_template(
        "index.html",
        results=results,
        error=error,
        total_analyzed=total_analyzed,
        fraud_count=fraud_count,
        genuine_count=genuine_count
    )


# ==========================================
# 9. DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():

    conn = get_connection()

    total = conn.execute(
        "SELECT COUNT(*) FROM transactions"
    ).fetchone()[0]

    fraud = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'Fraud'
    """).fetchone()[0]

    genuine = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'Genuine'
    """).fetchone()[0]

    trend_records = conn.execute("""
        SELECT id, fraud_probability
        FROM transactions
        ORDER BY id DESC
        LIMIT 20
    """).fetchall()

    conn.close()

    trend_records.reverse()

    trend_labels = [
        str(row[0]) for row in trend_records
    ]

    trend_probabilities = [
        round(float(row[1]) * 100, 2)
        for row in trend_records
    ]

    fraud_percent = (
        round(fraud / total * 100, 2) if total else 0
    )

    genuine_percent = (
        round(genuine / total * 100, 2) if total else 0
    )

    return render_template(
        "dashboard.html",
        total=total,
        fraud=fraud,
        genuine=genuine,
        fraud_percent=fraud_percent,
        genuine_percent=genuine_percent,
        trend_labels=trend_labels,
        trend_probabilities=trend_probabilities
    )


# ==========================================
# 10. TRANSACTION HISTORY
# ==========================================

@app.route("/history")
def history():

    page = max(request.args.get("page", 1, type=int), 1)

    search = request.args.get("search", "").strip()

    filter_type = request.args.get("filter", "all")

    conditions = []
    parameters = []

    # SEARCH BY TRANSACTION ID OR AMOUNT

    if search:

        conditions.append("""
            (
                CAST(id AS TEXT) LIKE ?
                OR CAST(amount AS TEXT) LIKE ?
            )
        """)

        parameters.extend([
            f"%{search}%",
            f"%{search}%"
        ])

    # FILTER FRAUD OR GENUINE

    if filter_type in ("Fraud", "Genuine"):

        conditions.append("prediction = ?")
        parameters.append(filter_type)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    conn = get_connection()

    total_records = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM transactions
        {where_clause}
        """,
        parameters
    ).fetchone()[0]

    # TOTAL DATABASE STATISTICS

    fraud = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'Fraud'
    """).fetchone()[0]

    genuine = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'Genuine'
    """).fetchone()[0]

    total_pages = max(
        1,
        (total_records + PER_PAGE - 1) // PER_PAGE
    )

    page = min(page, total_pages)

    offset = (page - 1) * PER_PAGE

    records = conn.execute(
        f"""
        SELECT *
        FROM transactions
        {where_clause}
        ORDER BY id DESC
        LIMIT ? OFFSET ?
        """,
        parameters + [PER_PAGE, offset]
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records,
        total=total_records,
        total_records=total_records,
        fraud=fraud,
        genuine=genuine,
        page=page,
        total_pages=total_pages,
        search=search,
        filter_type=filter_type,
        per_page=PER_PAGE
    )


# ==========================================
# 11. DELETE INDIVIDUAL TRANSACTION
# ==========================================

@app.route(
    "/delete-transaction/<int:transaction_id>",
    methods=["POST"]
)
def delete_transaction(transaction_id):

    conn = get_connection()

    cursor = conn.execute("""
        DELETE FROM transactions
        WHERE id = ?
    """, (transaction_id,))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    if deleted:
        flash(
            f"Transaction #{transaction_id} deleted successfully.",
            "success"
        )
    else:
        flash(
            "Transaction not found.",
            "error"
        )

    # Return to the same history page and filters

    page = request.form.get("page", "1")
    search = request.form.get("search", "")
    filter_type = request.form.get("filter", "all")

    return redirect(url_for(
        "history",
        page=page,
        search=search,
        filter=filter_type
    ))


# ==========================================
# 12. TRANSACTION DETAILS
# ==========================================

def transaction_detail_view(transaction_id):

    conn = get_connection()

    record = conn.execute("""
        SELECT *
        FROM transactions
        WHERE id = ?
    """, (transaction_id,)).fetchone()

    conn.close()

    if record is None:
        abort(404)

    probability = round(float(record[4]) * 100, 2)

    return render_template(
        "transaction_details.html",
        record=record,
        transaction=record,
        transaction_id=record[0],
        transaction_time=record[1],
        amount=record[2],
        prediction=record[3],
        fraud_probability=probability,
        probability=probability
    )


app.add_url_rule(
    "/transaction/<int:transaction_id>",
    endpoint="transaction_details",
    view_func=transaction_detail_view
)

app.add_url_rule(
    "/transaction-detail/<int:transaction_id>",
    endpoint="transaction_detail",
    view_func=transaction_detail_view
)


# ==========================================
# 13. DOWNLOAD COMPLETE DATABASE AS CSV
# ==========================================

@app.route("/download")
def download_results():

    def generate_csv():

        conn = get_connection()

        cursor = conn.execute("""
            SELECT
                id,
                transaction_time,
                amount,
                prediction,
                fraud_probability
            FROM transactions
            ORDER BY id ASC
        """)

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Transaction_ID",
            "Date_Time",
            "Amount",
            "Prediction",
            "Fraud_Probability"
        ])

        yield output.getvalue()

        output.seek(0)
        output.truncate(0)

        try:

            for row in cursor:

                writer.writerow([
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    round(float(row[4]) * 100, 2)
                ])

                yield output.getvalue()

                output.seek(0)
                output.truncate(0)

        finally:
            cursor.close()
            conn.close()

    return Response(
        generate_csv(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=complete_fraud_database.csv"
        }
    )


# ==========================================
# 14. ABOUT PROJECT
# ==========================================

@app.route("/about")
def about():

    return render_template("about.html")


# ==========================================
# 15. MODEL PERFORMANCE
# ==========================================

@app.route("/performance")
def performance():

    accuracy = model_metrics["accuracy"] * 100
    precision = model_metrics["precision"] * 100
    recall = model_metrics["recall"] * 100
    f1_score = model_metrics["f1_score"] * 100

    matrix = model_metrics["confusion_matrix"]

    return render_template(
        "performance.html",
        accuracy=round(accuracy, 2),
        precision=round(precision, 2),
        recall=round(recall, 2),
        f1_score=round(f1_score, 2),
        matrix=matrix,
        confusion_matrix=matrix,
        threshold=round(FRAUD_THRESHOLD * 100, 2)
    )


# ==========================================
# 16. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    create_database()

    app.run(debug=True)
