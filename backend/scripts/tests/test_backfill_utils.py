import sys
from pathlib import Path

import psycopg2
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from backfill_utils import has_data, rollback_or_reconnect  # noqa: E402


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
