"""
Memory Store — SQLite-backed memory for solved problems and corrections.

Supports:
- Saving solved problems with all pipeline data
- Text-based similarity search for retrieving past solutions
- Storing OCR/ASR corrections for self-learning
"""

import sqlite3
import json
import os
from datetime import datetime
from config import MEMORY_DB_PATH, MEMORY_SIMILAR_TOP_K


class MemoryStore:
    """SQLite-backed memory store for solved problems and corrections."""

    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize database tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS solved_problems (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_type TEXT,
                raw_input TEXT,
                parsed_question TEXT,
                topic TEXT,
                retrieved_context TEXT,
                solution TEXT,
                explanation TEXT,
                verifier_outcome TEXT,
                confidence REAL,
                user_feedback TEXT DEFAULT '',
                feedback_comment TEXT DEFAULT '',
                timestamp TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT,
                corrected_text TEXT,
                source TEXT,
                comment TEXT DEFAULT '',
                timestamp TEXT
            )
        """)

        conn.commit()
        conn.close()

    def save_problem(self, input_type: str, raw_input: str, parsed_question: str,
                     topic: str, retrieved_context: str, solution: str,
                     explanation: str, verifier_outcome: str, confidence: float,
                     user_feedback: str = "", feedback_comment: str = ""):
        """Save a solved problem to memory."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO solved_problems
            (input_type, raw_input, parsed_question, topic, retrieved_context,
             solution, explanation, verifier_outcome, confidence,
             user_feedback, feedback_comment, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            input_type, raw_input, parsed_question, topic, retrieved_context,
            solution, explanation, verifier_outcome, confidence,
            user_feedback, feedback_comment, datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

    def update_feedback(self, problem_id: int, feedback: str, comment: str = ""):
        """Update user feedback on a solved problem."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE solved_problems
            SET user_feedback = ?, feedback_comment = ?
            WHERE id = ?
        """, (feedback, comment, problem_id))

        conn.commit()
        conn.close()

    def search_similar(self, query: str, top_k: int = MEMORY_SIMILAR_TOP_K) -> list[dict]:
        """
        Search for similar solved problems using text matching.

        Uses simple text-based similarity (LIKE queries on parsed_question).
        For production, this could be replaced with embedding-based search.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Extract key terms from query for matching
        words = [w.strip().lower() for w in query.split() if len(w.strip()) > 2]

        if not words:
            conn.close()
            return []

        # Build LIKE conditions for key terms
        conditions = []
        params = []
        for word in words[:5]:  # limit to 5 search terms
            conditions.append("(LOWER(parsed_question) LIKE ? OR LOWER(raw_input) LIKE ?)")
            params.extend([f"%{word}%", f"%{word}%"])

        where_clause = " OR ".join(conditions)

        cursor.execute(f"""
            SELECT id, input_type, raw_input, parsed_question, topic,
                   solution, explanation, verifier_outcome, confidence,
                   user_feedback, feedback_comment, timestamp
            FROM solved_problems
            WHERE user_feedback != 'incorrect'
            AND ({where_clause})
            ORDER BY timestamp DESC
            LIMIT ?
        """, params + [top_k])

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return results

    def save_correction(self, original: str, corrected: str, source: str, comment: str = ""):
        """Save an OCR/ASR/parser correction for learning."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO corrections (original_text, corrected_text, source, comment, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (original, corrected, source, comment, datetime.now().isoformat()))

        conn.commit()
        conn.close()

    def get_corrections(self, source: str | None = None) -> list[dict]:
        """Get stored corrections, optionally filtered by source."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        if source:
            cursor.execute(
                "SELECT * FROM corrections WHERE source = ? ORDER BY timestamp DESC",
                (source,)
            )
        else:
            cursor.execute("SELECT * FROM corrections ORDER BY timestamp DESC")

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return results

    def apply_known_corrections(self, text: str, source: str) -> str:
        """
        Apply known corrections from past feedback to new text.

        This is the self-learning mechanism: if we've seen OCR/ASR errors
        before and the user corrected them, apply those corrections.
        """
        corrections = self.get_corrections(source)
        result = text
        for correction in corrections:
            original = correction["original_text"]
            corrected = correction["corrected_text"]
            # Only apply exact substring corrections (not whole-text replacements)
            if len(original) < len(result) and original in result:
                result = result.replace(original, corrected)
        return result

    def get_stats(self) -> dict:
        """Get memory statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM solved_problems")
        total_problems = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM solved_problems WHERE user_feedback = 'correct'")
        correct = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM solved_problems WHERE user_feedback = 'incorrect'")
        incorrect = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM corrections")
        total_corrections = cursor.fetchone()[0]

        conn.close()

        return {
            "total_problems": total_problems,
            "correct_feedback": correct,
            "incorrect_feedback": incorrect,
            "total_corrections": total_corrections,
        }

    def get_recent_problems(self, limit: int = 10) -> list[dict]:
        """Get recently solved problems."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, input_type, parsed_question, topic, solution,
                   confidence, user_feedback, timestamp
            FROM solved_problems
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return results
