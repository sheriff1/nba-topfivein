import sys
from pathlib import Path

import psycopg2
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from backfill_utils import (  # noqa: E402
    ensure_connection,
    has_data,
    rollback_or_reconnect,
    safe_rollback,
)


def test_all_none_is_no_data():
    assert not has_data({1: {"a": None, "b": None}, 2: {"a": None}})


def test_nan_counts_as_empty():
    assert not has_data({1: {"a": float("nan")}})


def test_real_value_is_data():
    assert has_data({1: {"a": None, "b": 0}})


def test_zero_and_empty_string_are_data():
    assert has_data({1: {"a": 0}})
    assert has_data({1: {"a": ""}})


def test_nested_and_tuple():
    assert not has_data(({"x": None}, {1: {"starters": {"pts": None}, "bench": {"pts": None}}}))
    assert has_data(({"x": None}, {1: {"starters": {"pts": 12}}}))


def test_empty_containers_are_no_data():
    assert not has_data({})
    assert not has_data(None)


class _FakeCursor:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeConn:
    def __init__(self, rollback_error=None):
        self.rollback_error = rollback_error
        self.rolled_back = False
        self.closed = False
        self.new_cursor = _FakeCursor()

    def rollback(self):
        if self.rollback_error:
            raise self.rollback_error
        self.rolled_back = True

    def cursor(self):
        return self.new_cursor

    def close(self):
        self.closed = True


def test_rollback_keeps_a_healthy_connection():
    conn, cur = _FakeConn(), _FakeCursor()

    def connect():
        raise AssertionError("must not reconnect")

    assert rollback_or_reconnect(conn, cur, connect) == (conn, cur)
    assert conn.rolled_back


@pytest.mark.parametrize("error", [
    psycopg2.InterfaceError("connection already closed"),
    psycopg2.OperationalError("SSL SYSCALL error: Operation timed out"),
])
def test_rollback_reconnects_when_the_connection_is_dead(error):
    dead, old_cur = _FakeConn(rollback_error=error), _FakeCursor()
    fresh = _FakeConn()

    conn, cur = rollback_or_reconnect(dead, old_cur, lambda: fresh)

    assert conn is fresh
    assert cur is fresh.new_cursor
    assert dead.closed and old_cur.closed


def test_rollback_does_not_swallow_unrelated_errors():
    conn = _FakeConn(rollback_error=ValueError("boom"))
    with pytest.raises(ValueError):
        rollback_or_reconnect(conn, _FakeCursor(), lambda: _FakeConn())


class _PingCursor:
    def __init__(self, error):
        self.error = error

    def execute(self, sql):
        if self.error:
            raise self.error

    def close(self):
        pass


class _PingConn:
    def __init__(self, closed=False, ping_error=None):
        self.closed = closed
        self.ping_error = ping_error
        self.rolled_back = False
        self.close_called = False

    def cursor(self):
        return _PingCursor(self.ping_error)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.close_called = True


def test_safe_rollback_ignores_a_dead_connection():
    safe_rollback(_FakeConn(rollback_error=psycopg2.InterfaceError("closed")))
    safe_rollback(_FakeConn(rollback_error=psycopg2.OperationalError("SSL SYSCALL")))


def test_safe_rollback_rolls_back_a_healthy_connection():
    conn = _FakeConn()
    safe_rollback(conn)
    assert conn.rolled_back


def test_safe_rollback_does_not_swallow_unrelated_errors():
    with pytest.raises(ValueError):
        safe_rollback(_FakeConn(rollback_error=ValueError("boom")))


def test_ensure_connection_keeps_a_live_connection():
    conn = _PingConn()

    def connect():
        raise AssertionError("must not reconnect")

    assert ensure_connection(conn, connect) is conn
    assert conn.rolled_back  # the ping's transaction is ended


def test_ensure_connection_replaces_a_closed_connection():
    dead, fresh = _PingConn(closed=True), _PingConn()
    assert ensure_connection(dead, lambda: fresh) is fresh
    assert dead.close_called


@pytest.mark.parametrize("error", [
    psycopg2.OperationalError("SSL SYSCALL error: Operation timed out"),
    psycopg2.InterfaceError("connection already closed"),
])
def test_ensure_connection_replaces_a_connection_that_fails_the_ping(error):
    dead, fresh = _PingConn(ping_error=error), _PingConn()
    assert ensure_connection(dead, lambda: fresh) is fresh
    assert dead.close_called
