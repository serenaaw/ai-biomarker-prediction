"""Manage portal accounts in hospital.db (e.g. clinician accounts for UAT doctors).

Run the app once first so the database has the full_name / report_role columns.
Passwords are always typed at a hidden prompt (never on the command line) and stored as
PBKDF2-HMAC-SHA256 with a random 16-byte salt: "pbkdf2$<iterations>$<salt hex>$<hash hex>".

  List accounts:
    .venv\\Scripts\\python create_user.py --list

  Create a clinician account (prompts for the password):
    .venv\\Scripts\\python create_user.py --staff-id UM200 --full-name "Ahmad bin Ali" --report-role clinician

  Change the password of an existing account (prompts):
    .venv\\Scripts\\python create_user.py --staff-id UM123 --set-password

  Make an account choose a new password at its next login (e.g. default accounts):
    .venv\\Scripts\\python create_user.py --staff-id UM123 --force-password-change

  Change an existing account's report role:
    .venv\\Scripts\\python create_user.py --staff-id UM123 --set-report-role other

--report-role   'clinician' -> PDF shows "Reviewing clinician: <full name>"
                'other'     -> PDF shows a blank line (default)
Every account is a doctor account (sees its own cases). Accounts named in ADMIN_USERS see all cases and the
Admin page; there is no separate access role any more (old "specialist" rows are treated as doctors).
The full name is printed exactly as typed; nothing (e.g. "Dr.") is added.
"""
import argparse
import getpass
import hashlib
import os
import sqlite3
import sys
import time
from pathlib import Path

DB_PATH = Path(__file__).with_name("hospital.db")
PBKDF2_ITERATIONS = 260_000      # same as app.py
MIN_PASSWORD_LEN = 8             # same rule as the sign-up form


def hash_password(password):
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def ask_password():
    pwd = getpass.getpass("Password: ")
    if len(pwd) < MIN_PASSWORD_LEN:
        sys.exit(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if pwd != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    return pwd


def connect():
    if not DB_PATH.exists():
        sys.exit(f"{DB_PATH} not found - run the app once to create it.")
    conn = sqlite3.connect(DB_PATH)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    if not {"full_name", "report_role"} <= cols:
        sys.exit("hospital.db has not been migrated yet - start the app once, then re-run this script.")
    return conn


def list_users(conn):
    rows = conn.execute("SELECT staff_id, full_name, report_role, role, password FROM users ORDER BY id").fetchall()
    print(f"{'staff_id':<10} {'full_name':<28} {'report_role':<12} {'access_role':<12} password_format")
    for staff_id, full_name, report_role, role, pwd in rows:
        fmt = "pbkdf2" if (pwd or "").startswith("pbkdf2$") else "OLD unsalted sha256 (upgraded at next login)"
        shown = "doctor" if role in (None, "", "doctor") else f"{role} (treated as doctor)"
        print(f"{staff_id:<10} {full_name or '':<28} {report_role or '':<12} {shown:<12} {fmt}")


def main():
    p = argparse.ArgumentParser(description="Manage portal accounts in hospital.db.")
    p.add_argument("--list", action="store_true", help="list accounts")
    p.add_argument("--staff-id", help="login ID, e.g. UM200")
    p.add_argument("--full-name", help="name printed on the PDF, exactly as typed")
    p.add_argument("--report-role", choices=["clinician", "other"], default="other")
    p.add_argument("--set-password", action="store_true", help="change the password of an existing --staff-id (prompts)")
    p.add_argument("--set-report-role", choices=["clinician", "other"],
                   help="change the report role of an existing --staff-id")
    p.add_argument("--force-password-change", action="store_true",
                   help="make --staff-id choose a new password at next login")
    a = p.parse_args()
    conn = connect()

    if a.list:
        list_users(conn)
    elif a.force_password_change:
        if not a.staff_id:
            p.error("--force-password-change needs --staff-id")
        if "must_change_password" not in {r[1] for r in conn.execute("PRAGMA table_info(users)")}:
            sys.exit("hospital.db has not been migrated yet - start the app once, then re-run this script.")
        n = conn.execute("UPDATE users SET must_change_password=1 WHERE staff_id=?", (a.staff_id,)).rowcount
        conn.commit()
        if not n:
            sys.exit(f"No account with staff_id {a.staff_id!r}.")
        print(f"{a.staff_id}: must change password at next login.")
    elif a.set_password:
        if not a.staff_id:
            p.error("--set-password needs --staff-id")
        if not conn.execute("SELECT 1 FROM users WHERE staff_id=?", (a.staff_id,)).fetchone():
            sys.exit(f"No account with staff_id {a.staff_id!r}.")
        conn.execute("UPDATE users SET password=? WHERE staff_id=?", (hash_password(ask_password()), a.staff_id))
        conn.commit()
        print(f"{a.staff_id}: password changed.")
    elif a.set_report_role:
        if not a.staff_id:
            p.error("--set-report-role needs --staff-id")
        n = conn.execute("UPDATE users SET report_role=? WHERE staff_id=?",
                         (a.set_report_role, a.staff_id)).rowcount
        conn.commit()
        if not n:
            sys.exit(f"No account with staff_id {a.staff_id!r}.")
        print(f"{a.staff_id}: report_role = {a.set_report_role}")
    else:
        if not (a.staff_id and a.full_name and a.full_name.strip()):
            p.error("creating an account needs --staff-id and --full-name (or use --list)")
        if conn.execute("SELECT 1 FROM users WHERE LOWER(staff_id)=LOWER(?)", (a.staff_id,)).fetchone():
            sys.exit(f"staff_id {a.staff_id!r} already exists.")
        pwd = ask_password()
        name = a.full_name.strip()
        cols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
        if "created_at" in cols:
            conn.execute("INSERT INTO users (staff_id, name, password, role, full_name, report_role, created_at) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (a.staff_id, name, hash_password(pwd), "doctor", name, a.report_role,
                          time.strftime("%Y-%m-%d %H:%M")))
        else:
            conn.execute("INSERT INTO users (staff_id, name, password, role, full_name, report_role) VALUES (?,?,?,?,?,?)",
                         (a.staff_id, name, hash_password(pwd), "doctor", name, a.report_role))
        conn.commit()
        print(f"Created {a.staff_id}: full_name={name!r}, report_role={a.report_role} (doctor account)")
    conn.close()


if __name__ == "__main__":
    main()
