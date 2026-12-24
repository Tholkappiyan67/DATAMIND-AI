"""Validates SQL before DuckDB runs it.

Layers of defense:
1. This validator enforces policy rules and gives clear error messages.
2. The DuckDB connection disables external file access and extensions (duckdb_manager.py).
3. Only one table, named 'dataset', is registered, so no other data is reachable.
"""

import re

from backend.utils.exceptions import UnsafeSQLError

ALLOWED_TABLE = "dataset"
MAX_SQL_LENGTH = 2000

FORBIDDEN_TOKENS = frozenset({
    "insert", "update", "delete", "merge", "drop", "alter", "create", "truncate",
    "attach", "detach", "copy", "pragma", "install", "load", "set", "reset",
    "export", "import", "call", "grant", "revoke", "vacuum", "checkpoint",
    "describe", "show", "use", "prepare", "execute", "deallocate", "begin",
    "commit", "rollback", "transaction", "join", "with", "glob", "httpfs", "into",
})
FORBIDDEN_PREFIXES = ("read_", "write_")

# Single-quoted strings and double-quoted identifiers, which are blanked out before checks
_LITERAL_PATTERN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")


def validate_readonly_sql(sql: str) -> str:
    """Return the cleaned SQL if it passes every rule, otherwise raise UnsafeSQLError."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("The SQL query is empty.")
    if len(sql) > MAX_SQL_LENGTH:
        raise UnsafeSQLError(f"The SQL query is longer than {MAX_SQL_LENGTH} characters.")

    cleaned = sql.strip().rstrip(";").rstrip()
    # Remove literals first so keywords inside strings do not trigger false alarms
    stripped = _LITERAL_PATTERN.sub(" ", cleaned).lower()

    if "'" in stripped or '"' in stripped:
        raise UnsafeSQLError("The SQL query has unbalanced quotes.")
    if "--" in stripped or "/*" in stripped or "*/" in stripped:
        raise UnsafeSQLError("SQL comments are not allowed.")
    if ";" in stripped:
        raise UnsafeSQLError("Only one SQL statement is allowed.")

    tokens = re.findall(r"[a-z_][a-z0-9_]*", stripped)
    if not tokens or tokens[0] != "select":
        raise UnsafeSQLError("Only SELECT statements are allowed.")

    for token in tokens:
        if token in FORBIDDEN_TOKENS or token.startswith(FORBIDDEN_PREFIXES):
            raise UnsafeSQLError(f"The keyword or function '{token}' is not allowed.")

    _check_table_access(stripped)
    return cleaned


def _check_table_access(stripped: str) -> None:
    """Allow only FROM dataset. Every FROM must reference the allowed table."""
    from_count = len(re.findall(r"\bfrom\b", stripped))
    allowed_refs = re.findall(rf"\bfrom\s+{ALLOWED_TABLE}\b", stripped)

    if from_count == 0 or len(allowed_refs) != from_count:
        raise UnsafeSQLError(
            f"Only the '{ALLOWED_TABLE}' table can be queried, and subqueries in FROM are not allowed."
        )
    if re.search(rf"\bfrom\s+{ALLOWED_TABLE}\b\s*,", stripped):
        raise UnsafeSQLError("Comma joins are not allowed.")