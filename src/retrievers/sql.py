from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

from src.utils.text import overlap_ratio


class SQLiteRetriever:
    def __init__(self, db_path: str = "data/structured.db") -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.bootstrap_demo_data()

    # ── Demo seed data ────────────────────────────────────────────────────────
    def bootstrap_demo_data(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS kpi_metrics (
                id             INTEGER PRIMARY KEY,
                quarter        TEXT,
                revenue_usd_mn REAL,
                gross_margin   REAL,
                region         TEXT
            )
        """)
        if self.conn.execute("SELECT COUNT(1) c FROM kpi_metrics").fetchone()["c"] == 0:
            self.conn.executemany(
                "INSERT INTO kpi_metrics (quarter,revenue_usd_mn,gross_margin,region) VALUES (?,?,?,?)",
                [("2025-Q1",120.5,0.42,"North America"),
                 ("2025-Q2",131.2,0.44,"Europe"),
                 ("2025-Q3",138.9,0.45,"Asia-Pacific"),
                 ("2025-Q4",149.1,0.47,"North America")],
            )
            self.conn.commit()

    # ── CSV ingestion ─────────────────────────────────────────────────────────
    def ingest_csv(self, csv_content: bytes, table_name: str) -> int:
        import csv, io
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", table_name).strip("_") or "imported_table"
        text      = csv_content.decode("utf-8-sig", errors="ignore")
        reader    = csv.DictReader(io.StringIO(text))
        rows      = list(reader)
        if not rows:
            return 0

        original_headers = reader.fieldnames or []
        headers = [re.sub(r"[^a-zA-Z0-9_]", "_", h.strip()) for h in original_headers]

        def _is_numeric(original_col: str) -> bool:
            sample = [r.get(original_col,"").strip() for r in rows[:20]
                      if r.get(original_col,"").strip()]
            if not sample:
                return False
            try:
                [float(v.replace(",","")) for v in sample]
                return True
            except ValueError:
                return False

        col_types = {h: ("REAL" if _is_numeric(original_headers[i]) else "TEXT")
                     for i, h in enumerate(headers) if i < len(original_headers)}

        self.conn.execute(f"DROP TABLE IF EXISTS [{safe_name}]")
        col_defs = ", ".join(f"[{h}] {col_types.get(h,'TEXT')}" for h in headers)
        self.conn.execute(f"CREATE TABLE [{safe_name}] (id INTEGER PRIMARY KEY, {col_defs})")

        placeholders = ", ".join("?" for _ in headers)
        col_list     = ", ".join(f"[{h}]" for h in headers)
        inserted = 0
        for row in rows:
            values = []
            for i, h in enumerate(headers):
                raw = row.get(original_headers[i],"").strip() if i < len(original_headers) else ""
                if col_types.get(h) == "REAL":
                    try:    values.append(float(raw.replace(",","")))
                    except: values.append(None)
                else:
                    values.append(raw)
            self.conn.execute(f"INSERT INTO [{safe_name}] ({col_list}) VALUES ({placeholders})", values)
            inserted += 1
        self.conn.commit()
        return inserted

    # ── Schema helpers ────────────────────────────────────────────────────────
    def _tables(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return [r["name"] for r in rows]

    def get_schema(self) -> str:
        """
        Return a rich schema string for all tables — fed to the LLM.
        Includes column names, types, row count, and 3 sample rows so the
        LLM can see the actual data shape and column naming conventions.
        """
        parts = []
        for table in self._tables():
            try:
                info  = self.conn.execute(f"PRAGMA table_info([{table}])").fetchall()
                cols  = ", ".join(f"{r['name']} ({r['type']})" for r in info)
                count = self.conn.execute(f"SELECT COUNT(1) c FROM [{table}]").fetchone()["c"]

                # 3 sample rows so LLM sees real values and naming conventions
                sample_rows = self.conn.execute(f"SELECT * FROM [{table}] LIMIT 3").fetchall()
                samples_str = "\n".join(
                    f"  Row {i+1}: {json.dumps(dict(r), ensure_ascii=True)}"
                    for i, r in enumerate(sample_rows)
                )
                parts.append(
                    f"Table: {table} ({count} rows)\n"
                    f"Columns: {cols}\n"
                    f"Sample rows:\n{samples_str}"
                )
            except Exception:
                pass
        return "\n\n".join(parts)

    def execute_safe(self, sql: str) -> list[dict[str, Any]]:
        """
        Execute a SELECT-only SQL query safely.
        Blocks any destructive statements (DROP, DELETE, UPDATE, INSERT, etc.).
        Returns list of row dicts.
        """
        clean = sql.strip().rstrip(";")
        first_word = clean.split()[0].upper() if clean.split() else ""
        if first_word not in ("SELECT", "WITH"):
            raise ValueError(f"Only SELECT queries are allowed. Got: {first_word}")

        # Extra safety — block stacked statements
        if ";" in clean:
            raise ValueError("Multiple statements not allowed.")

        rows = self.conn.execute(clean).fetchall()
        return [dict(r) for r in rows]

    def list_tables(self) -> list[dict[str, Any]]:
        result = []
        for table in self._tables():
            try:
                count = self.conn.execute(f"SELECT COUNT(1) c FROM [{table}]").fetchone()["c"]
                cols  = [d[0] for d in self.conn.execute(f"SELECT * FROM [{table}] LIMIT 0").description or []]
                result.append({"table": table, "rows": count, "columns": cols})
            except Exception:
                pass
        return result

    def drop_table(self, table_name: str) -> None:
        safe = re.sub(r"[^a-zA-Z0-9_]", "_", table_name)
        self.conn.execute(f"DROP TABLE IF EXISTS [{safe}]")
        self.conn.commit()

    # ── NL → SQL search (LLM-powered) ────────────────────────────────────────
    def nl_search(self, query: str, llm: Any, k: int = 5) -> list[dict[str, Any]]:
        """
        Convert a natural language question into SQL using the LLM,
        execute it against the local SQLite database, and return results
        formatted as RetrievedDoc dicts.

        Falls back to keyword overlap search if LLM is unavailable or
        the generated SQL fails to execute.
        """
        schema = self.get_schema()
        if not schema:
            return []

        if llm is None or not getattr(llm, "available", False):
            return self.search(query, k=k)

        result = llm.json_response(
            system_prompt=(
                "You are a SQLite expert. Given a database schema with sample rows and a user question, "
                "generate a single valid SQLite SELECT query that fully answers the question.\n\n"
                "RULES:\n"
                "1. Only SELECT statements — never DELETE, DROP, UPDATE, INSERT.\n"
                "2. Use SQLite syntax only.\n"
                "3. Use column names EXACTLY as shown in the schema.\n"
                "4. For text search: use case-insensitive LIKE — "
                "   WHERE LOWER(col) LIKE LOWER('%value%')\n"
                "5. IMPORTANT — split name columns: if the schema has separate first name and "
                "   last name columns (e.g. First_Name, Last_Name) and the user asks for a full "
                "   name, search BOTH columns OR concatenate them:\n"
                "   WHERE LOWER(First_Name || ' ' || Last_Name) LIKE LOWER('%Kristine Cox%')\n"
                "6. For counting: SELECT COUNT(*) AS total ...\n"
                "7. For aggregations: use GROUP BY.\n"
                "8. For column names containing spaces use square brackets: [column name].\n"
                "9. Look at the sample rows to understand the actual values and formats.\n"
                "10. Return ONLY JSON with one key: sql (string)."
            ),
            user_prompt=f"Schema:\n{schema}\n\nQuestion: {query}",
        )

        generated_sql = (result or {}).get("sql", "").strip()

        if generated_sql:
            try:
                rows = self.execute_safe(generated_sql)
                if rows:
                    # Format result rows as a single readable document
                    result_text = f"SQL Query: {generated_sql}\n\nResult ({len(rows)} rows):\n"
                    result_text += json.dumps(rows, indent=2, ensure_ascii=True)
                    return [{
                        "id":       "sql-nlq-result",
                        "content":  result_text,
                        "source":   "sqlite:nl_query",
                        "score":    0.95,
                        "metadata": {
                            "generated_sql": generated_sql,
                            "row_count":     len(rows),
                            "query_type":    "nl_to_sql",
                        },
                    }]
                else:
                    # Query ran but returned no rows — tell the LLM
                    return [{
                        "id":       "sql-nlq-empty",
                        "content":  f"SQL Query: {generated_sql}\n\nResult: No matching rows found.",
                        "source":   "sqlite:nl_query",
                        "score":    0.80,
                        "metadata": {"generated_sql": generated_sql, "row_count": 0},
                    }]
            except Exception as e:
                # SQL execution failed — fall back to keyword search
                pass

        # Fallback: keyword overlap
        return self.search(query, k=k)

    # ── Keyword overlap search (fallback) ─────────────────────────────────────
    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for table in self._tables():
            try:
                rows = self.conn.execute(f"SELECT * FROM [{table}]").fetchall()
            except Exception:
                continue
            for row in rows:
                row_dict = dict(row)
                row_text = json.dumps(row_dict, ensure_ascii=True)
                score    = overlap_ratio(query, f"{table} {row_text}")
                if score <= 0:
                    continue
                scored.append({
                    "id":       f"sql-{table}-{row_dict.get('id', len(scored))}",
                    "content":  row_text,
                    "source":   f"sqlite:{table}",
                    "score":    round(score, 3),
                    "metadata": {"table": table},
                })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
