"""Shared helpers for the supplementary backfill scripts (fetch_*.py)."""
import math

import psycopg2


def has_data(value):
    """True if any leaf value (in nested dicts/lists/tuples) is a real value.

    NBA sometimes returns well-formed rows whose stat columns are all empty
    (None/NaN) for games that just finished. Writing those marks nothing as
    filled, so the scripts treat them as "no data published yet".
    """
    if value is None:
        return False
    if isinstance(value, dict):
        return any(has_data(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(has_data(v) for v in value)
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def load_endpoint(endpoint_cls, **kwargs):
    """Construct an nba_api endpoint, returning None if NBA has no payload yet.

    For games whose box score isn't published yet, nba_api's constructor
    raises AttributeError ('NoneType' object has no attribute 'get') while
    parsing the empty response. That is "not published yet", not bad data, so
    callers treat None as waiting and retry on the next run.
    """
    try:
        return endpoint_cls(**kwargs)
    except AttributeError:
        return None


def rollback_or_reconnect(conn, cur, connect):
    """Roll back the failed transaction, reconnecting if the server dropped us.

    The backfill scripts hold one connection open while they wait on slow NBA
    API calls. A long wait can leave that connection dead (Neon closes idle
    connections), and rolling back a dead connection raises, which used to
    crash the script and stop the whole pipeline. Returns (conn, cur), either
    the originals or a fresh pair, so the caller's retry loop carries on.
    """
    try:
        conn.rollback()
        return conn, cur
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        for closable in (cur, conn):
            try:
                closable.close()
            except Exception:
                pass
        new_conn = connect()
        return new_conn, new_conn.cursor()


def safe_rollback(conn):
    """Roll back, ignoring a connection the server has already dropped.

    For error handlers that only want to clean up: a dead connection makes
    rollback() raise, which would mask the original error and crash the run.
    """
    try:
        conn.rollback()
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        pass


def ensure_connection(conn, connect):
    """Return conn if it still answers, otherwise a fresh connection from connect().

    Call this after a slow step (an NBA API call) and before DB writes, for
    scripts whose helpers take a connection and so cannot reconnect themselves.
    """
    if not conn.closed:
        try:
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.close()
            conn.rollback()  # end the transaction the ping opened
            return conn
        except (psycopg2.OperationalError, psycopg2.InterfaceError):
            pass
    try:
        conn.close()
    except Exception:
        pass
    return connect()
