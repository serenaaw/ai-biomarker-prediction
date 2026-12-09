import streamlit as st
import os, re, time, logging, hmac, threading
import sqlite3
import hashlib
from config import DB_PATH, get_setting, SUMMARY_PROMPT_VERSION, TEMPLATE_SOURCE
from perf import record, timed_fn

# ── Database ───────────────────────────────────────────────────────────────────
# Backend: the local SQLite file (DB_PATH) by default. If the DATABASE_URL setting (environment, .env or st.secrets) is
# set, a hosted PostgreSQL is used instead (e.g. Neon), so accounts, cases and PDFs survive Streamlit Cloud restarts.
# Every helper below opens a short-lived connection and closes it, so Streamlit reruns never hold or leak connections.
# The connection string is never printed or logged.
_FORCED = {"backend": None, "url": None}          # set by use_sqlite() / use_postgres() (tools and tests only)
PG_CONNECT_WAITS = (0.5, 1.5, 3.0)                 # retries while a sleeping free-tier database wakes up
PG_CONNECT_TIMEOUT_S = 10

def use_sqlite(path=None):
    """Tools/tests: always use the SQLite file `path` (or DB_PATH), whatever DATABASE_URL says."""
    global DB_PATH
    if path:
        DB_PATH = path
    _FORCED.update(backend="sqlite", url=None)

def use_postgres(url):
    """Tools/tests: use this PostgreSQL connection string (never printed)."""
    _FORCED.update(backend="postgres", url=url)

def database_url():
    """The PostgreSQL connection string in use, or None for SQLite."""
    if _FORCED["backend"] == "sqlite":
        return None
    if _FORCED["backend"] == "postgres":
        return _FORCED["url"]
    return (get_setting("DATABASE_URL", "") or "").strip() or None

def backend():
    return "postgres" if database_url() else "sqlite"

class _Row(tuple):
    """A result row readable by position (r[0]) and by column name (r["staff_id"]), like sqlite3.Row."""
    def __new__(cls, values, names):
        r = super().__new__(cls, values); r._names = names; return r
    def keys(self):
        return list(self._names)
    def __getitem__(self, k):
        return super().__getitem__(self._names.index(k) if isinstance(k, str) else k)

class _PGCursor:
    def __init__(self, cur):
        self._cur = cur
    def _wrap(self, r):
        return None if r is None else _Row(r, [d.name for d in self._cur.description])
    def fetchone(self):
        return self._wrap(self._cur.fetchone())
    def fetchall(self):
        return [self._wrap(r) for r in self._cur.fetchall()]
    def __iter__(self):
        return iter(self.fetchall())
    @property
    def rowcount(self):
        return self._cur.rowcount

def _pg_sql(sql):
    """SQLite-style '?' placeholders -> psycopg '%s' (a literal % is doubled first). No query here has '?' in a literal."""
    return sql.replace("%", "%%").replace("?", "%s")

class _PGConn:
    """psycopg connection with the small part of the sqlite3 API this app uses. close() hands a healthy connection back
    to the small pool below (any open transaction is rolled back first) instead of closing it."""
    def __init__(self, conn, url=None):
        self._conn, self._url = conn, url
    def execute(self, sql, params=()):
        cur = self._conn.cursor()
        cur.execute(_pg_sql(sql), tuple(params))
        return _PGCursor(cur)
    def executemany(self, sql, seq):
        cur = self._conn.cursor()
        cur.executemany(_pg_sql(sql), [tuple(p) for p in seq])
        return _PGCursor(cur)
    def commit(self):
        self._conn.commit()
    def rollback(self):
        self._conn.rollback()
    def close(self):
        conn, self._conn = self._conn, None
        if conn is not None:
            _pool_put(conn, self._url)

# Connection reuse: opening a PostgreSQL connection (TLS, login) costs far more than a query, and every page rerun runs
# a few queries. Up to PG_POOL_MAX idle connections are kept per server process; each is used by one caller at a time.
# One idle for more than PG_IDLE_CHECK_S is tested with SELECT 1 before reuse and replaced if it died (Neon suspends
# an idle database after about 5 minutes, which drops its connections).
PG_POOL_MAX = 4
PG_IDLE_CHECK_S = 60
_POOL = {"url": None, "idle": []}            # idle: [(psycopg connection, time it was returned)]
_POOL_LOCK = threading.Lock()

def _pool_get(url):
    """A healthy idle connection for this URL, or None."""
    with _POOL_LOCK:
        if _POOL["url"] != url:              # another database (tests / tools): forget the old connections
            old, _POOL["idle"], _POOL["url"] = _POOL["idle"], [], url
        else:
            old = []
    for conn, _ in old:
        _quiet_close(conn)
    while True:
        with _POOL_LOCK:
            if not _POOL["idle"]:
                return None
            conn, since = _POOL["idle"].pop()
        if conn.closed or conn.broken:
            _quiet_close(conn)
            continue
        if time.monotonic() - since > PG_IDLE_CHECK_S:
            try:
                conn.execute("SELECT 1")
                conn.rollback()
            except Exception:
                logging.getLogger("ummc.db").info("Idle database connection was stale; reconnecting")
                _quiet_close(conn)
                continue
        return conn

def _pool_put(conn, url):
    try:
        if not conn.closed and not conn.broken:
            conn.rollback()                  # never hand on an open transaction
            with _POOL_LOCK:
                if _POOL["url"] == url and len(_POOL["idle"]) < PG_POOL_MAX:
                    _POOL["idle"].append((conn, time.monotonic()))
                    return
    except Exception:
        pass
    _quiet_close(conn)

def _quiet_close(conn):
    try:
        conn.close()
    except Exception:
        pass

def _pg_connect(url):
    reused = _pool_get(url)
    if reused is not None:
        return _PGConn(reused, url)
    import psycopg
    last = None
    for wait in (*PG_CONNECT_WAITS, None):
        try:
            t0 = time.perf_counter()
            conn = psycopg.connect(url, connect_timeout=PG_CONNECT_TIMEOUT_S)
            record("DB connect (new connection)", time.perf_counter() - t0)
            return _PGConn(conn, url)
        except psycopg.OperationalError as e:   # dropped / sleeping database: retry briefly
            last = e
            logging.getLogger("ummc.db").warning("Database connection failed (%s); %s", type(e).__name__,
                                                  f"retrying in {wait}s" if wait else "giving up")
            if wait is None:
                break
            time.sleep(wait)
    # The driver's message may name the host or user: raise a clean error instead (type only, no connection details)
    raise DatabaseUnavailable(f"Could not connect to the database ({type(last).__name__}) after "
                              f"{len(PG_CONNECT_WAITS) + 1} attempts.") from None

class DatabaseUnavailable(RuntimeError):
    """The hosted database could not be reached (message carries no connection details)."""

def get_db():
    url = database_url()
    if url:
        return _pg_connect(url)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def is_postgres(conn):
    return isinstance(conn, _PGConn)

def table_columns(conn, table):
    """Column names of a table on either backend (PRAGMA table_info on SQLite)."""
    if is_postgres(conn):
        return {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns "
                                           "WHERE table_schema = current_schema() AND table_name = ?", (table,))}
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}

def insert_returning_id(conn, sql, params):
    """Run an INSERT and return the new row id (RETURNING id on PostgreSQL, lastrowid on SQLite)."""
    if is_postgres(conn):
        return conn.execute(sql + " RETURNING id", params).fetchone()[0]
    return conn.execute(sql, params).lastrowid

def db_binary(data, conn=None):
    """Value for a binary column (PDF): sqlite3.Binary on SQLite, plain bytes (BYTEA) on PostgreSQL."""
    return bytes(data) if (conn is not None and is_postgres(conn)) else sqlite3.Binary(data)

def integrity_errors():
    """Exception classes for a unique-constraint violation on either backend."""
    errs = [sqlite3.IntegrityError]
    try:
        import psycopg
        errs.append(psycopg.IntegrityError)
    except ImportError:
        pass
    return tuple(errs)

# PostgreSQL schema: the final SQLite schema (after all its upgrades) in one go. REAL -> DOUBLE PRECISION (no float4
# rounding), report_pdf -> BYTEA, ids -> BIGSERIAL; usernames unique case-insensitively.
PG_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        id                   BIGSERIAL PRIMARY KEY,
        staff_id             TEXT UNIQUE NOT NULL,
        name                 TEXT NOT NULL,
        password             TEXT NOT NULL,
        role                 TEXT DEFAULT 'doctor',
        report_role          TEXT DEFAULT 'other' CHECK (report_role IN ('clinician', 'other')),
        full_name            TEXT,
        created_at           TEXT,
        must_change_password INTEGER DEFAULT 0)""",
    "CREATE UNIQUE INDEX IF NOT EXISTS users_staff_id_lower ON users (LOWER(staff_id))",
    """CREATE TABLE IF NOT EXISTS patients (
        id             BIGSERIAL PRIMARY KEY,
        patient_id     TEXT,
        age            DOUBLE PRECISION,
        tumour_size    DOUBLE PRECISION,
        hist_grade     INTEGER,
        ki67           DOUBLE PRECISION,
        uploaded_by    TEXT,
        created_at     TEXT,
        menopausal     TEXT,
        lymph_nodes    TEXT,
        laterality     TEXT,
        family_history INTEGER DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS predictions (
        id                     BIGSERIAL PRIMARY KEY,
        patient_db_id          BIGINT REFERENCES patients(id),
        case_id                TEXT,
        er_status              TEXT,
        pr_status              TEXT,
        her2_status            TEXT,
        molecular_subtype      TEXT,
        confidence             DOUBLE PRECISION,
        tissue_density         TEXT,
        summary                TEXT,
        created_at             TEXT,
        report_pdf             BYTEA,
        summary_source         TEXT,
        summary_prompt_version INTEGER,
        er_prob                DOUBLE PRECISION,
        pr_prob                DOUBLE PRECISION,
        her2_prob              DOUBLE PRECISION,
        model_backbone         TEXT)""",
]

def _flag_legacy_hashes(conn):
    """Accounts still on the old unsalted SHA-256 hash must choose a new password at their next login."""
    legacy = [r[0] for r in conn.execute("SELECT id, password, must_change_password FROM users")
              if re.fullmatch(r"[0-9a-f]{64}", r[1] or "") and not r[2]]
    if legacy:
        conn.executemany("UPDATE users SET must_change_password=1 WHERE id=?", [(i,) for i in legacy])
    conn.commit()

@timed_fn("DB init (tables)")
def init_db():
    conn = get_db()
    if is_postgres(conn):                 # tables created automatically on first connection
        try:
            for stmt in PG_SCHEMA:
                conn.execute(stmt)
            conn.commit()
            _flag_legacy_hashes(conn)
        finally:
            conn.close()
        return
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            staff_id     TEXT UNIQUE NOT NULL,
            name         TEXT NOT NULL,
            password     TEXT NOT NULL,
            role         TEXT DEFAULT 'doctor'
        );
        CREATE TABLE IF NOT EXISTS patients (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id     TEXT,
            age            REAL,
            tumour_size    REAL,
            hist_grade     INTEGER,
            ki67           REAL,
            menopausal     TEXT,
            lymph_nodes    TEXT,
            laterality     TEXT,
            family_history INTEGER DEFAULT 0,
            uploaded_by    TEXT,
            created_at     TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_db_id     INTEGER,
            case_id           TEXT,
            er_status         TEXT,
            pr_status         TEXT,
            her2_status       TEXT,
            molecular_subtype TEXT,
            confidence        REAL,
            tissue_density    TEXT,
            summary           TEXT,
            created_at        TEXT,
            FOREIGN KEY (patient_db_id) REFERENCES patients(id)
        );
    """)
    # Add new columns if upgrading from old DB
    for col, defn in [
        ("menopausal",     "TEXT"),
        ("lymph_nodes",    "TEXT"),
        ("laterality",     "TEXT"),
        ("family_history", "INTEGER DEFAULT 0"),
    ]:
        try:
            conn.execute(f"ALTER TABLE patients ADD COLUMN {col} {defn}")
            conn.commit()
        except Exception:
            pass  # column already exists
    try:
        conn.execute("ALTER TABLE predictions ADD COLUMN summary_source TEXT")
        conn.commit()
    except Exception:
        pass  # column already exists; existing rows keep their summary with source NULL
    try:
        conn.execute("ALTER TABLE predictions ADD COLUMN report_pdf BLOB")
        conn.commit()
    except Exception:
        pass  # column already exists
    try:
        # Prompt version the cached summary was written with; older ones are not reused
        conn.execute("ALTER TABLE predictions ADD COLUMN summary_prompt_version INTEGER")
        conn.commit()
    except Exception:
        pass  # column already exists
    # Receptor probabilities (of the predicted class, as shown in the UI) and the backbone name.
    # Added only if missing; default NULL, so rows saved before this stay blank.
    pred_cols = {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}
    for col, defn in [("er_prob", "REAL"), ("pr_prob", "REAL"), ("her2_prob", "REAL"),
                      ("model_backbone", "TEXT")]:
        if col not in pred_cols:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} {defn} DEFAULT NULL")
    conn.commit()
    # report_role ('clinician' | 'other') decides how the PDF shows the reviewing clinician;
    # it is separate from `role`, which controls Case History access.
    user_cols    = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
    if "report_role" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN report_role TEXT DEFAULT 'other' "
                     "CHECK (report_role IN ('clinician', 'other'))")
    added_full_name = "full_name" not in user_cols
    if added_full_name:
        conn.execute("ALTER TABLE users ADD COLUMN full_name TEXT")
    if "created_at" not in user_cols:   # sign-up time; NULL for accounts created before this column
        conn.execute("ALTER TABLE users ADD COLUMN created_at TEXT")
    if "must_change_password" not in user_cols:   # 1 = user must choose a new password at next login
        conn.execute("ALTER TABLE users ADD COLUMN must_change_password INTEGER DEFAULT 0")
    conn.commit()

    # No default accounts are seeded: create accounts with create_user.py or the sign-up form.
    if added_full_name:   # one-off: copy the stored name as-is
        conn.execute("UPDATE users SET full_name = name WHERE full_name IS NULL")
    # Accounts still on the old unsalted SHA-256 hash (e.g. old default accounts) must choose a new password at
    # their next login. The password itself is not changed and no account is deleted.
    legacy = [r[0] for r in conn.execute("SELECT id, password, must_change_password FROM users")
              if re.fullmatch(r"[0-9a-f]{64}", r[1] or "") and not r[2]]
    if legacy:
        conn.executemany("UPDATE users SET must_change_password=1 WHERE id=?", [(i,) for i in legacy])
    conn.commit()
    conn.close()

@st.cache_resource(show_spinner=False)
def init_db_once(db_path):
    """Runs init_db() once per server process for this database file, not on every rerun.
    A failure is not cached, so the next rerun tries again."""
    init_db()
    return True

def reviewing_clinician(user):
    """full_name exactly as stored for 'clinician' accounts, else None (blank line in the PDF)."""
    if (user or {}).get("report_role") == "clinician" and (user.get("full_name") or "").strip():
        return user["full_name"].strip()
    return None

# ── Passwords: PBKDF2-HMAC-SHA256, random 16-byte salt per user ──────────────────
# Stored as "pbkdf2$<iterations>$<salt hex>$<hash hex>". create_user.py uses the same format.
PBKDF2_ITERATIONS = 260_000

def hash_password(password):
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"

def verify_password(password, stored):
    """(ok, needs_upgrade). Accepts the new PBKDF2 format and the old unsalted SHA-256
    (64 hex chars); an old hash that verifies must be upgraded by the caller."""
    stored = stored or ""
    if stored.startswith("pbkdf2$"):
        try:
            _, iters, salt_hex, hash_hex = stored.split("$")
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        except (ValueError, TypeError):
            return False, False
        ok = hmac.compare_digest(dk.hex(), hash_hex)
        return ok, ok and int(iters) < PBKDF2_ITERATIONS
    if re.fullmatch(r"[0-9a-f]{64}", stored):          # legacy unsalted SHA-256
        return hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).hexdigest(), stored), True
    return False, False

def authenticate(staff_id, password):
    """Returns the user row (without the password field) or None. A legacy SHA-256 hash is
    upgraded to PBKDF2 on the first successful login."""
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM users WHERE staff_id=?", (staff_id,)).fetchone()
        if not row:
            hash_password(password)   # similar time whether or not the account exists
            return None
        ok, upgrade = verify_password(password, row["password"])
        if not ok:
            return None
        if upgrade:
            conn.execute("UPDATE users SET password=? WHERE id=?", (hash_password(password), row["id"]))
            conn.commit()
        user = dict(row)
    finally:
        conn.close()
    user.pop("password", None)   # never keep the hash in session state
    return user

SIGNUP_ROLES = {"Clinician": "clinician", "Other": "other"}   # stored in users.report_role; never "admin"
USERNAME_RE = re.compile(r"[A-Za-z0-9._-]{3,40}")
USERNAME_RULE = ("Usernames use 3 to 40 plain letters, digits, dots, dashes or underscores (no spaces or other "
                 "characters).")

def admin_usernames():
    """Usernames (staff IDs) with the admin role, from ADMIN_USERS in .env (comma separated), or
    st.secrets if the variable is not set. Default: nobody. Re-read on every call so a .env change
    applies on the next rerun. Matched trimmed and case-insensitively."""
    return {u.strip().casefold() for u in get_setting("ADMIN_USERS", "").split(",") if u.strip()}

def is_admin(user):
    """True only if the logged-in account exists in the DB and its username is in ADMIN_USERS.
    Admin is never stored in the DB and can't be chosen at sign-up."""
    staff_id = ((user or {}).get("staff_id") or "").strip()
    if not staff_id or staff_id.casefold() not in admin_usernames():
        return False
    conn = get_db()
    try:
        row = conn.execute("SELECT 1 FROM users WHERE id=? AND staff_id=?",
                           ((user or {}).get("id"), staff_id)).fetchone()
    finally:
        conn.close()
    return row is not None

def create_account(full_name, username, password, confirm, role_label):
    """Self sign-up. Returns (ok, message); never raises. New accounts get access role
    'doctor' (own cases only) and the self-declared report_role."""
    full_name, username = (full_name or "").strip(), (username or "").strip()
    if not (full_name and username and password and confirm and role_label):
        return False, "Please fill in all fields."
    if len(full_name) < 2:
        return False, "Full name must be at least 2 characters."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    if password != confirm:
        return False, "The two passwords do not match."
    if role_label not in SIGNUP_ROLES or str(role_label).strip().lower() == "admin":
        return False, "Please choose a role."
    if not USERNAME_RE.fullmatch(username):
        # Plain ASCII only, so a look-alike of an ADMIN_USERS name (other alphabets, invisible characters, spaces)
        # cannot be registered. Admin rights need the exact ADMIN_USERS name (trimmed, any capitalisation); the admin
        # account can be registered first, and the duplicate check below refuses any second registration of it.
        return False, USERNAME_RULE
    try:
        conn = get_db()
        try:
            if conn.execute("SELECT 1 FROM users WHERE LOWER(staff_id) = LOWER(?)", (username,)).fetchone():
                return False, "That username is already taken. Please choose another."
            conn.execute(
                "INSERT INTO users (staff_id, name, password, role, full_name, report_role, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (username, full_name, hash_password(password), "doctor",
                 full_name, SIGNUP_ROLES[role_label], time.strftime("%Y-%m-%d %H:%M")))
            conn.commit()
        finally:
            conn.close()
    except integrity_errors():
        return False, "That username is already taken. Please choose another."
    except Exception:
        logging.getLogger("ummc.accounts").exception("Account creation failed for %r", username)
        return False, "The account could not be created. Please try again later."
    return True, f"Account created for {username}. You can now log in."

def patient_id_exists(patient_id):
    """True if this Patient ID (trimmed, case-insensitive) is already used by any user."""
    conn = get_db()
    try:
        return conn.execute("SELECT 1 FROM patients WHERE UPPER(TRIM(patient_id)) = UPPER(TRIM(?)) LIMIT 1",
                            (patient_id,)).fetchone() is not None
    finally:
        conn.close()

def patient_id_owners(patient_id):
    """Staff IDs that have already saved a case under this Patient ID (trimmed, case-insensitive)."""
    conn = get_db()
    try:
        return {r[0] for r in conn.execute(
            "SELECT DISTINCT uploaded_by FROM patients WHERE UPPER(TRIM(patient_id)) = UPPER(TRIM(?))",
            (patient_id,))}
    finally:
        conn.close()

def next_patient_id():
    """Default Patient ID, unique across ALL users: A001, A002, ... (first free number)."""
    conn = get_db()
    try:
        used = {(r[0] or "").strip().upper() for r in conn.execute("SELECT patient_id FROM patients")}
    finally:
        conn.close()
    n = len(used) + 1
    while f"A{n:03d}" in used:
        n += 1
    return f"A{n:03d}"

@timed_fn("DB save patient")
def save_patient(patient_id, age, tumour_size, hist_grade, ki67,
                 menopausal, lymph_nodes, laterality, family_history, uploaded_by):
    conn = get_db()
    try:
        pid = insert_returning_id(conn,
            """INSERT INTO patients
               (patient_id,age,tumour_size,hist_grade,ki67,
                menopausal,lymph_nodes,laterality,family_history,
                uploaded_by,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (patient_id, age, tumour_size, hist_grade, ki67,
             menopausal, lymph_nodes, laterality, int(family_history),
             uploaded_by, time.strftime("%Y-%m-%d %H:%M"))
        )
        conn.commit()
    finally:
        conn.close()
    return pid

@timed_fn("DB save prediction")
def save_prediction(patient_db_id, case_id, er, pr, her2, subtype, conf, density,
                    er_prob=None, pr_prob=None, her2_prob=None, model_backbone=None):
    conn = get_db()
    try:
        conn.execute(
            """INSERT INTO predictions
               (patient_db_id,case_id,er_status,pr_status,her2_status,
                molecular_subtype,confidence,tissue_density,created_at,
                er_prob,pr_prob,her2_prob,model_backbone)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (patient_db_id, case_id, er, pr, her2, subtype, conf, density,
             time.strftime("%Y-%m-%d %H:%M"), er_prob, pr_prob, her2_prob, model_backbone)
        )
        conn.commit()
    finally:
        conn.close()

def update_summary(patient_db_id, case_id, summary, source):
    conn = get_db()
    try:
        conn.execute(
            "UPDATE predictions SET summary=?, summary_source=?, summary_prompt_version=? "
            "WHERE patient_db_id=? AND case_id=?",
            (summary, source, SUMMARY_PROMPT_VERSION, patient_db_id, case_id)
        )
        conn.commit()
    finally:
        conn.close()

def get_cached_summary(patient_db_id, case_id):
    """Previously generated AI summary for this case, so reopening doesn't call the API again.
    Template fallbacks and summaries written by an older prompt version are not returned."""
    conn = get_db()
    try:
        row  = conn.execute(
            "SELECT summary, summary_source FROM predictions "
            "WHERE patient_db_id=? AND case_id=? AND summary IS NOT NULL "
            "AND summary_source IS NOT NULL AND summary_source != ? "
            "AND summary_prompt_version = ?",
            (patient_db_id, case_id, TEMPLATE_SOURCE, SUMMARY_PROMPT_VERSION)
        ).fetchone()
    finally:
        conn.close()
    return (row["summary"], row["summary_source"]) if row else None

@timed_fn("DB save report PDF")
def save_report_pdf(patient_db_id, pdf_bytes):
    conn = get_db()
    try:
        conn.execute(
            "UPDATE predictions SET report_pdf=? WHERE patient_db_id=?",
            (db_binary(pdf_bytes, conn), patient_db_id)
        )
        conn.commit()
    finally:
        conn.close()

def get_report_pdf(prediction_id):
    conn = get_db()
    try:
        row  = conn.execute("SELECT report_pdf FROM predictions WHERE id=?",
                            (prediction_id,)).fetchone()
    finally:
        conn.close()
    return bytes(row["report_pdf"]) if row and row["report_pdf"] else None

@timed_fn("DB Case History query")
def get_history(scope, staff_id):
    """Case History rows. scope "all" (ADMIN_USERS only; the caller checks is_admin) -> every user's cases; anything
    else -> only staff_id's own cases. The old "specialist" role no longer widens the scope (treated as a doctor)."""
    conn = get_db()
    if scope == "all":
        rows = conn.execute("""
            SELECT p.patient_id, p.age, p.tumour_size, p.hist_grade, p.ki67,
                   p.menopausal, p.lymph_nodes, p.laterality, p.family_history,
                   p.uploaded_by, p.created_at,
                   pr.case_id, pr.er_status, pr.pr_status, pr.her2_status,
                   pr.molecular_subtype, pr.confidence, pr.tissue_density,
                   pr.er_prob, pr.pr_prob, pr.her2_prob, pr.model_backbone,
                   pr.id AS prediction_id, CASE WHEN pr.report_pdf IS NOT NULL THEN 1 ELSE 0 END AS has_report
            FROM patients p JOIN predictions pr ON p.id = pr.patient_db_id
            ORDER BY pr.created_at DESC
        """).fetchall()
    else:
        rows = conn.execute("""
            SELECT p.patient_id, p.age, p.tumour_size, p.hist_grade, p.ki67,
                   p.menopausal, p.lymph_nodes, p.laterality, p.family_history,
                   p.uploaded_by, p.created_at,
                   pr.case_id, pr.er_status, pr.pr_status, pr.her2_status,
                   pr.molecular_subtype, pr.confidence, pr.tissue_density,
                   pr.er_prob, pr.pr_prob, pr.her2_prob, pr.model_backbone,
                   pr.id AS prediction_id, CASE WHEN pr.report_pdf IS NOT NULL THEN 1 ELSE 0 END AS has_report
            FROM patients p JOIN predictions pr ON p.id = pr.patient_db_id
            WHERE p.uploaded_by = ?
            ORDER BY pr.created_at DESC
        """, (staff_id,)).fetchall()
    conn.close()
    return [dict(zip(r.keys(), r)) if isinstance(r, _Row) else dict(r) for r in rows]

# ── Admin exports ──────────────────────────────────────────────────────────────
# (export column, table alias, DB column). Only columns that exist in this DB are exported.
# er_prob/pr_prob/her2_prob/model_backbone are blank for cases saved before they were recorded.
# Ki-67 is no longer collected, so it is not exported (the DB column and old values are kept).
ADMIN_CASE_COLUMNS = [
    ("case_id",             "pr", "case_id"),
    ("created_at",          "pr", "created_at"),
    ("patient_id",          "p",  "patient_id"),
    ("age",                 "p",  "age"),
    ("tumour_size",         "p",  "tumour_size"),
    ("hist_grade",          "p",  "hist_grade"),
    ("lymph_nodes",         "p",  "lymph_nodes"),
    ("er_prediction",       "pr", "er_status"),
    ("er_probability",      "pr", "er_prob"),
    ("pr_prediction",       "pr", "pr_status"),
    ("pr_probability",      "pr", "pr_prob"),
    ("her2_prediction",     "pr", "her2_status"),
    ("her2_probability",    "pr", "her2_prob"),
    ("subtype_prediction",  "pr", "molecular_subtype"),
    ("subtype_probability", "pr", "confidence"),
    ("model_backbone",      "pr", "model_backbone"),
    ("tissue_coverage",     "pr", "tissue_density"),
    ("summary_source",      "pr", "summary_source"),
    ("run_by",              "p",  "uploaded_by"),
]

def _csv_safe(df):
    """Stop spreadsheet formula injection: text cells starting with = + - @ (or tab/CR) get a
    leading apostrophe. Numbers are left as they are."""
    import pandas as pd
    def fix(v):
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
    # Any non-numeric column (object or pandas string dtype) is checked cell by cell
    return df.apply(lambda col: col if pd.api.types.is_numeric_dtype(col) else col.map(fix))

def admin_cases_df():
    import pandas as pd
    conn = get_db()
    try:
        have = {"p": table_columns(conn, "patients"), "pr": table_columns(conn, "predictions")}
        cols = [(out, t, c) for out, t, c in ADMIN_CASE_COLUMNS if c in have[t]]
        sql = ("SELECT " + ", ".join(f"{t}.{c} AS {out}" for out, t, c in cols) +
               " FROM predictions pr LEFT JOIN patients p ON p.id = pr.patient_db_id"
               " ORDER BY pr.created_at")
        if is_postgres(conn):
            return pd.DataFrame.from_records([tuple(r) for r in conn.execute(sql).fetchall()],
                                             columns=[out for out, _, _ in cols], coerce_float=True)
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

def admin_users_df():
    """username, full name, role, created_at. The password column is never selected."""
    import pandas as pd
    conn = get_db()
    try:
        have = table_columns(conn, "users")
        rows = conn.execute(
            "SELECT staff_id, COALESCE(full_name, name) AS full_name, role, "
            + ("report_role, " if "report_role" in have else "'other' AS report_role, ")
            + ("created_at " if "created_at" in have else "NULL AS created_at ")
            + "FROM users ORDER BY id").fetchall()
    finally:
        conn.close()
    admins = admin_usernames()
    return pd.DataFrame([{
        "username":   r["staff_id"],
        "full_name":  r["full_name"],
        "role":       "admin" if r["staff_id"].casefold() in admins
                      else ("clinician" if r["report_role"] == "clinician" else "other"),
        "case_history_access": "all cases" if r["staff_id"].casefold() in admins else "own cases",
        "created_at": r["created_at"],
    } for r in rows], columns=["username", "full_name", "role", "case_history_access", "created_at"])
