"""
ExamOracle - Community

Students post exam questions (typed, photographed, or imported from a whole paper),
answer each other, comment, vote, and the person who asked marks the answer that
helped. ExamOracle can add its own answer from the notes to any question.

Everything is kept in one SQLite file (community.db, or the path in EXAMORACLE_DB).
Passwords are stored only as salted PBKDF2-SHA256 hashes.

Reputation: +10 for each upvote on your answer, +5 on your question,
+15 for an accepted answer, -2 for each downvote.
"""

import hashlib
import hmac
import io
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).parent
DB_PATH = Path(os.environ.get("EXAMORACLE_DB", ROOT / "community.db"))
UPLOADS_DIR = ROOT / "community_uploads"

PBKDF2_ROUNDS = 240_000
MAX_TITLE, MAX_BODY, MAX_COMMENT = 300, 20_000, 1_000
MAX_ATTACHMENT = 8 * 1024 * 1024
USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,24}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    pw_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    subject TEXT NOT NULL DEFAULT '',
    marks INTEGER,
    year INTEGER,
    tags TEXT NOT NULL DEFAULT '',          -- comma separated, lower case
    attachment TEXT,                        -- file name inside community_uploads/
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    question_id INTEGER NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    user_id INTEGER REFERENCES users(id),   -- NULL for ExamOracle's own answer
    body TEXT NOT NULL,
    is_auto INTEGER NOT NULL DEFAULT 0,
    accepted INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS votes (
    user_id INTEGER NOT NULL REFERENCES users(id),
    kind TEXT NOT NULL CHECK (kind IN ('question', 'answer')),
    target_id INTEGER NOT NULL,
    value INTEGER NOT NULL CHECK (value IN (-1, 1)),
    PRIMARY KEY (user_id, kind, target_id)
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    kind TEXT NOT NULL CHECK (kind IN ('question', 'answer')),
    target_id INTEGER NOT NULL,
    body TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS materials (          -- who uploaded which notes / paper file
    folder TEXT NOT NULL,
    file TEXT NOT NULL,
    user_id INTEGER REFERENCES users(id),
    created_at REAL NOT NULL,
    PRIMARY KEY (folder, file)
);
CREATE INDEX IF NOT EXISTS answers_q ON answers(question_id);
CREATE INDEX IF NOT EXISTS comments_t ON comments(kind, target_id);
CREATE INDEX IF NOT EXISTS votes_t ON votes(kind, target_id);
"""


class CommunityError(ValueError):
    """A problem to show to the user (bad input, not allowed...)."""


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)


# ---------- accounts ----------
def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def register(username: str, password: str):
    username = username.strip()
    if not USERNAME.match(username):
        raise CommunityError("Username: 3-24 letters, digits, '.', '_' or '-'.")
    if len(password) < 8:
        raise CommunityError("Password: at least 8 characters.")
    salt = secrets.token_hex(16)
    try:
        with connect() as con:
            cur = con.execute("INSERT INTO users (username, pw_hash, salt, created_at) VALUES (?, ?, ?, ?)",
                              (username, _hash(password, salt), salt, time.time()))
            return {"id": cur.lastrowid, "username": username}
    except sqlite3.IntegrityError:
        raise CommunityError("That username is taken.") from None


def login(username: str, password: str):
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if row is None:
        _hash(password, "00" * 16)          # same work either way, so timing doesn't reveal usernames
        return None
    if hmac.compare_digest(_hash(password, row["salt"]), row["pw_hash"]):
        return {"id": row["id"], "username": row["username"]}
    return None


# ---------- helpers ----------
def _clean(text: str, limit: int, what: str, required=True) -> str:
    text = (text or "").strip()
    if required and not text:
        raise CommunityError(f"{what} can't be empty.")
    if len(text) > limit:
        raise CommunityError(f"{what} is too long ({len(text)} characters, the limit is {limit}).")
    return text


def _tags(tags) -> str:
    if isinstance(tags, str):
        tags = tags.split(",")
    cleaned = []
    for t in tags:
        t = re.sub(r"[^a-z0-9+#. -]", "", t.strip().lower())[:30]
        if t and t not in cleaned:
            cleaned.append(t)
    return ",".join(cleaned[:8])


def save_attachment(name: str, data: bytes) -> str:
    """Store an image or PDF attached to a question; returns the stored file name."""
    if len(data) > MAX_ATTACHMENT:
        raise CommunityError("Attachments can be at most 8 MB.")
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        if not data.startswith(b"%PDF"):
            raise CommunityError("That file is not a valid PDF.")
    elif ext in (".png", ".jpg", ".jpeg"):
        from PIL import Image
        try:
            Image.open(io.BytesIO(data)).verify()
        except Exception:
            raise CommunityError("That file is not a valid image.") from None
    else:
        raise CommunityError("Attach a PDF, PNG or JPG.")
    UPLOADS_DIR.mkdir(exist_ok=True)
    stored = f"{uuid.uuid4().hex}{ext}"
    (UPLOADS_DIR / stored).write_bytes(data)
    return stored


def attachment_path(stored: str) -> Path | None:
    if not stored or not re.fullmatch(r"[0-9a-f]{32}\.(pdf|png|jpe?g)", stored):
        return None
    p = UPLOADS_DIR / stored
    return p if p.exists() else None


SCORE = "COALESCE((SELECT SUM(value) FROM votes v WHERE v.kind = '{kind}' AND v.target_id = {alias}.id), 0)"


# ---------- questions ----------
def post_question(user_id: int, title: str, body: str = "", subject: str = "", marks=None, year=None,
                  tags="", attachment: str | None = None) -> int:
    title = _clean(title, MAX_TITLE, "The question")
    body = _clean(body, MAX_BODY, "The details", required=False)
    subject = _clean(subject, 60, "The subject", required=False)
    marks = int(marks) if marks else None
    year = int(year) if year else None
    with connect() as con:
        cur = con.execute(
            "INSERT INTO questions (user_id, title, body, subject, marks, year, tags, attachment, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, title, body, subject, marks, year, _tags(tags), attachment, time.time()))
        return cur.lastrowid


def list_questions(search: str = "", subject: str = "", tag: str = "", sort: str = "newest",
                   unanswered_only: bool = False, limit: int = 30, offset: int = 0):
    where, args = [], []
    if search.strip():
        for word in search.split()[:8]:
            where.append("(q.title LIKE ? OR q.body LIKE ? OR q.tags LIKE ?)")
            args += [f"%{word}%"] * 3
    if subject:
        where.append("q.subject = ? COLLATE NOCASE")
        args.append(subject)
    if tag:
        where.append("(',' || q.tags || ',') LIKE ?")
        args.append(f"%,{tag.lower()},%")
    having = "HAVING human_answers = 0" if unanswered_only else ""
    order = {"newest": "q.created_at DESC",
             "top": "score DESC, q.created_at DESC",
             "active": "last_activity DESC"}.get(sort, "q.created_at DESC")
    sql = f"""
        SELECT q.*, u.username,
               {SCORE.format(kind='question', alias='q')} AS score,
               (SELECT COUNT(*) FROM answers a WHERE a.question_id = q.id) AS answer_count,
               (SELECT COUNT(*) FROM answers a WHERE a.question_id = q.id AND a.is_auto = 0) AS human_answers,
               (SELECT MAX(accepted) FROM answers a WHERE a.question_id = q.id) AS solved,
               MAX(q.created_at, COALESCE((SELECT MAX(created_at) FROM answers a WHERE a.question_id = q.id), 0))
                   AS last_activity
        FROM questions q JOIN users u ON u.id = q.user_id
        {"WHERE " + " AND ".join(where) if where else ""}
        GROUP BY q.id {having}
        ORDER BY {order} LIMIT ? OFFSET ?"""
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args + [limit, offset])]


def get_question(qid: int):
    with connect() as con:
        row = con.execute(f"""SELECT q.*, u.username, {SCORE.format(kind='question', alias='q')} AS score
                              FROM questions q JOIN users u ON u.id = q.user_id WHERE q.id = ?""",
                          (qid,)).fetchone()
    return dict(row) if row else None


def delete_question(qid: int, user_id: int):
    q = get_question(qid)
    if not q or q["user_id"] != user_id:
        raise CommunityError("You can only delete your own questions.")
    with connect() as con:
        answer_ids = [r[0] for r in con.execute("SELECT id FROM answers WHERE question_id = ?", (qid,))]
        for aid in answer_ids:
            con.execute("DELETE FROM votes WHERE kind = 'answer' AND target_id = ?", (aid,))
            con.execute("DELETE FROM comments WHERE kind = 'answer' AND target_id = ?", (aid,))
        con.execute("DELETE FROM votes WHERE kind = 'question' AND target_id = ?", (qid,))
        con.execute("DELETE FROM comments WHERE kind = 'question' AND target_id = ?", (qid,))
        con.execute("DELETE FROM answers WHERE question_id = ?", (qid,))
        con.execute("DELETE FROM questions WHERE id = ?", (qid,))
    p = attachment_path(q["attachment"])
    if p:
        p.unlink(missing_ok=True)


def subjects():
    with connect() as con:
        return [r[0] for r in con.execute(
            "SELECT DISTINCT subject FROM questions WHERE subject != '' ORDER BY subject COLLATE NOCASE")]


def popular_tags(limit: int = 20):
    counts = {}
    with connect() as con:
        for (tags,) in con.execute("SELECT tags FROM questions WHERE tags != ''"):
            for t in tags.split(","):
                counts[t] = counts.get(t, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


# ---------- answers ----------
def list_answers(qid: int):
    with connect() as con:
        return [dict(r) for r in con.execute(f"""
            SELECT a.*, u.username, {SCORE.format(kind='answer', alias='a')} AS score
            FROM answers a LEFT JOIN users u ON u.id = a.user_id
            WHERE a.question_id = ?
            ORDER BY a.accepted DESC, score DESC, a.is_auto DESC, a.created_at ASC""", (qid,))]


def post_answer(qid: int, user_id: int, body: str) -> int:
    body = _clean(body, MAX_BODY, "Your answer")
    if not get_question(qid):
        raise CommunityError("That question no longer exists.")
    with connect() as con:
        cur = con.execute("INSERT INTO answers (question_id, user_id, body, created_at) VALUES (?, ?, ?, ?)",
                          (qid, user_id, body, time.time()))
        return cur.lastrowid


def set_auto_answer(qid: int, body: str):
    """ExamOracle's own answer from the notes: at most one per question, replaced when regenerated."""
    with connect() as con:
        row = con.execute("SELECT id FROM answers WHERE question_id = ? AND is_auto = 1", (qid,)).fetchone()
        if row:
            con.execute("UPDATE answers SET body = ?, created_at = ? WHERE id = ?", (body, time.time(), row[0]))
            return row[0]
        cur = con.execute("INSERT INTO answers (question_id, user_id, body, is_auto, created_at) "
                          "VALUES (?, NULL, ?, 1, ?)", (qid, body, time.time()))
        return cur.lastrowid


def delete_answer(aid: int, user_id: int):
    with connect() as con:
        row = con.execute("SELECT user_id FROM answers WHERE id = ?", (aid,)).fetchone()
        if not row or row["user_id"] != user_id:
            raise CommunityError("You can only delete your own answers.")
        con.execute("DELETE FROM votes WHERE kind = 'answer' AND target_id = ?", (aid,))
        con.execute("DELETE FROM comments WHERE kind = 'answer' AND target_id = ?", (aid,))
        con.execute("DELETE FROM answers WHERE id = ?", (aid,))


def accept_answer(aid: int, user_id: int):
    """The asker marks the answer that solved it (click again to undo). One accepted answer per question."""
    with connect() as con:
        row = con.execute("""SELECT a.question_id, a.accepted, q.user_id AS asker
                             FROM answers a JOIN questions q ON q.id = a.question_id WHERE a.id = ?""",
                          (aid,)).fetchone()
        if not row:
            raise CommunityError("That answer no longer exists.")
        if row["asker"] != user_id:
            raise CommunityError("Only the person who asked can accept an answer.")
        con.execute("UPDATE answers SET accepted = 0 WHERE question_id = ?", (row["question_id"],))
        if not row["accepted"]:
            con.execute("UPDATE answers SET accepted = 1 WHERE id = ?", (aid,))


# ---------- votes ----------
def vote(user_id: int, kind: str, target_id: int, value: int):
    """Up (+1) or down (-1). Voting the same way again removes the vote."""
    if kind not in ("question", "answer") or value not in (-1, 1):
        raise CommunityError("Invalid vote.")
    table = "questions" if kind == "question" else "answers"
    with connect() as con:
        owner = con.execute(f"SELECT user_id FROM {table} WHERE id = ?", (target_id,)).fetchone()
        if owner is None:
            raise CommunityError("That post no longer exists.")
        if owner["user_id"] == user_id:
            raise CommunityError("You can't vote on your own post.")
        current = con.execute("SELECT value FROM votes WHERE user_id = ? AND kind = ? AND target_id = ?",
                              (user_id, kind, target_id)).fetchone()
        if current and current["value"] == value:
            con.execute("DELETE FROM votes WHERE user_id = ? AND kind = ? AND target_id = ?",
                        (user_id, kind, target_id))
        else:
            con.execute("INSERT OR REPLACE INTO votes (user_id, kind, target_id, value) VALUES (?, ?, ?, ?)",
                        (user_id, kind, target_id, value))


def my_votes(user_id: int | None, kind: str, ids):
    if not user_id or not ids:
        return {}
    marks = ",".join("?" * len(ids))
    with connect() as con:
        rows = con.execute(f"SELECT target_id, value FROM votes WHERE user_id = ? AND kind = ? "
                           f"AND target_id IN ({marks})", [user_id, kind, *ids])
        return {r["target_id"]: r["value"] for r in rows}


# ---------- comments ----------
def add_comment(user_id: int, kind: str, target_id: int, body: str) -> int:
    body = _clean(body, MAX_COMMENT, "The comment")
    if kind not in ("question", "answer"):
        raise CommunityError("Invalid comment target.")
    with connect() as con:
        cur = con.execute("INSERT INTO comments (user_id, kind, target_id, body, created_at) VALUES (?, ?, ?, ?, ?)",
                          (user_id, kind, target_id, body, time.time()))
        return cur.lastrowid


def list_comments(kind: str, target_id: int):
    with connect() as con:
        return [dict(r) for r in con.execute(
            """SELECT c.*, u.username FROM comments c JOIN users u ON u.id = c.user_id
               WHERE c.kind = ? AND c.target_id = ? ORDER BY c.created_at""", (kind, target_id))]


def delete_comment(cid: int, user_id: int):
    with connect() as con:
        row = con.execute("SELECT user_id FROM comments WHERE id = ?", (cid,)).fetchone()
        if not row or row["user_id"] != user_id:
            raise CommunityError("You can only delete your own comments.")
        con.execute("DELETE FROM comments WHERE id = ?", (cid,))


# ---------- reputation ----------
REPUTATION = """
    SELECT u.id, u.username,
      COALESCE((SELECT SUM(CASE WHEN v.value > 0 THEN 10 ELSE -2 END) FROM votes v
                JOIN answers a ON v.kind = 'answer' AND v.target_id = a.id WHERE a.user_id = u.id), 0)
    + COALESCE((SELECT SUM(CASE WHEN v.value > 0 THEN 5 ELSE -2 END) FROM votes v
                JOIN questions q ON v.kind = 'question' AND v.target_id = q.id WHERE q.user_id = u.id), 0)
    + 15 * (SELECT COUNT(*) FROM answers a WHERE a.user_id = u.id AND a.accepted = 1) AS reputation,
      (SELECT COUNT(*) FROM answers a WHERE a.user_id = u.id) AS answers,
      (SELECT COUNT(*) FROM answers a WHERE a.user_id = u.id AND a.accepted = 1) AS accepted,
      (SELECT COUNT(*) FROM questions q WHERE q.user_id = u.id) AS questions
    FROM users u
"""


def leaderboard(limit: int = 20):
    with connect() as con:
        return [dict(r) for r in con.execute(
            f"SELECT * FROM ({REPUTATION}) WHERE answers + questions > 0 "
            f"ORDER BY reputation DESC, accepted DESC, answers DESC LIMIT ?", (limit,))]


def reputation_of(user_id: int) -> int:
    with connect() as con:
        row = con.execute(f"SELECT reputation FROM ({REPUTATION}) WHERE id = ?", (user_id,)).fetchone()
    return row["reputation"] if row else 0


# ---------- shared material ----------
def record_material(folder: str, file: str, user_id: int | None):
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO materials (folder, file, user_id, created_at) VALUES (?, ?, ?, ?)",
                    (folder, file, user_id, time.time()))


def material_owner(folder: str, file: str):
    """user id of whoever uploaded the file; None for the bundled samples or unknown files."""
    with connect() as con:
        row = con.execute("SELECT user_id FROM materials WHERE folder = ? AND file = ?", (folder, file)).fetchone()
    return row["user_id"] if row else None


def forget_material(folder: str, file: str):
    with connect() as con:
        con.execute("DELETE FROM materials WHERE folder = ? AND file = ?", (folder, file))
