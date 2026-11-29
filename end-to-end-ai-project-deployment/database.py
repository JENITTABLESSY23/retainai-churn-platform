"""
Persistent SQLite Database Module for RetainAI Prediction History.
Manages schema initialization, indexed query execution, transaction-safe inserts,
and summary metrics generation.
"""
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("database")

DEFAULT_DB_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_DB_PATH = DEFAULT_DB_DIR / "history.db"


def get_db_path(custom_path: Optional[str] = None) -> Path:
    if custom_path:
        return Path(custom_path)
    env_path = os.environ.get("DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                prediction_type TEXT NOT NULL CHECK(prediction_type IN ('single', 'batch')),
                customer_id TEXT NOT NULL,
                tenure_months INTEGER NOT NULL,
                monthly_charges_usd REAL NOT NULL,
                churn_probability REAL NOT NULL,
                prediction INTEGER NOT NULL CHECK(prediction IN (0, 1)),
                predicted_class TEXT NOT NULL,
                model_version TEXT NOT NULL
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_timestamp ON prediction_history(timestamp_utc);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_customer ON prediction_history(customer_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_type ON prediction_history(prediction_type);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_classification ON prediction_history(prediction);")
        conn.commit()
    logger.info(f"Initialized database schema at {path}")


def insert_prediction(
    prediction_type: str,
    customer_id: str,
    tenure_months: int,
    monthly_charges_usd: float,
    churn_probability: float,
    prediction: int,
    predicted_class: str,
    model_version: str,
    db_path: Optional[str] = None,
    timestamp_utc: Optional[str] = None
) -> int:
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                timestamp_utc, prediction_type, customer_id, tenure_months,
                monthly_charges_usd, churn_probability, prediction, predicted_class, model_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ts, prediction_type, customer_id, tenure_months,
                monthly_charges_usd, churn_probability, prediction, predicted_class, model_version
            )
        )
        conn.commit()
        return cursor.lastrowid


def insert_batch_predictions(
    records: List[Dict[str, Any]],
    db_path: Optional[str] = None,
    timestamp_utc: Optional[str] = None
) -> int:
    if not records:
        return 0
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    rows_to_insert = []
    for r in records:
        rows_to_insert.append((
            ts,
            "batch",
            str(r["customer_id"]),
            int(r["tenure_months"]),
            float(r["monthly_charges_usd"]),
            float(r["churn_probability"]),
            int(r["prediction"]),
            str(r["predicted_class"]),
            str(r.get("model_version", "unknown"))
        ))

    with get_connection(db_path) as conn:
        cursor = conn.executemany(
            """
            INSERT INTO prediction_history (
                timestamp_utc, prediction_type, customer_id, tenure_months,
                monthly_charges_usd, churn_probability, prediction, predicted_class, model_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows_to_insert
        )
        conn.commit()
        return cursor.rowcount


def get_history(
    limit: int = 100,
    offset: int = 0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    prediction_type: Optional[str] = None,
    risk_category: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    conditions = []
    params: List[Any] = []

    if start_date:
        conditions.append("timestamp_utc >= ?")
        params.append(f"{start_date}T00:00:00")
    if end_date:
        conditions.append("timestamp_utc <= ?")
        params.append(f"{end_date}T23:59:59")
    if prediction_type and prediction_type.lower() in ("single", "batch"):
        conditions.append("prediction_type = ?")
        params.append(prediction_type.lower())
    if risk_category:
        if risk_category.lower() in ("high", "high risk", "churn"):
            conditions.append("prediction = 1")
        elif risk_category.lower() in ("low", "low risk", "retain"):
            conditions.append("prediction = 0")
    if customer_id and customer_id.strip():
        conditions.append("customer_id LIKE ?")
        params.append(f"%{customer_id.strip()}%")

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with get_connection(db_path) as conn:
        # Calculate summary metrics over matching records
        metrics_sql = f"""
            SELECT 
                COUNT(*) as total_count,
                COALESCE(SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END), 0) as high_risk_count,
                COALESCE(SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END), 0) as low_risk_count,
                COALESCE(AVG(churn_probability), 0.0) as avg_churn_prob
            FROM prediction_history {where_clause};
        """
        metrics_row = conn.execute(metrics_sql, params).fetchone()

        # Query paginated rows
        query_sql = f"""
            SELECT id, timestamp_utc, prediction_type, customer_id, tenure_months,
                   monthly_charges_usd, churn_probability, prediction, predicted_class, model_version
            FROM prediction_history {where_clause}
            ORDER BY id DESC
            LIMIT ? OFFSET ?;
        """
        rows = conn.execute(query_sql, params + [limit, offset]).fetchall()

        records = [dict(row) for row in rows]

        return {
            "total_count": metrics_row["total_count"],
            "high_risk_count": metrics_row["high_risk_count"],
            "low_risk_count": metrics_row["low_risk_count"],
            "avg_churn_probability": round(float(metrics_row["avg_churn_prob"]), 4),
            "limit": limit,
            "offset": offset,
            "records": records
        }


def clear_history(db_path: Optional[str] = None) -> int:
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM prediction_history;")
        conn.commit()
        return cursor.rowcount


# Initialize database automatically on import
try:
    init_db()
except Exception as exc:
    logger.warning(f"Could not initialize DB on import: {exc}")
