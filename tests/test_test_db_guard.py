"""The database test guard (``tests/conftest.py``) refuses prod, remote non-test and non-empty unmarked databases."""

from typing import Any

import pytest

from tests.conftest import TEST_DB_MARKER, assert_safe_test_target, ensure_test_database


def test_safe_target_refuses_prod_and_remote_non_test_databases() -> None:
    with pytest.raises(pytest.fail.Exception, match="YGG_ENV=prod"):
        assert_safe_test_target("prod", "127.0.0.1", "ygg_test")

    with pytest.raises(pytest.fail.Exception, match="non-local"):
        assert_safe_test_target("dev", "db.example.com", "ygg")

    # Local throwaway containers (CI, local_ci.py) and explicitly named *test* DBs pass.
    assert_safe_test_target("dev", "127.0.0.1", "ygg")
    assert_safe_test_target("dev", "localhost", "ygg")
    assert_safe_test_target("dev", "db.example.com", "ygg_test")


class _FakeConn:
    def __init__(self, *, marked: bool, has_data: bool) -> None:
        self.marked = marked
        self.has_data = has_data
        self.executed: list[tuple[str, dict[str, Any] | None]] = []

    async def scalar(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        sql = str(stmt)
        if "FROM settings" in sql:
            return 1 if self.marked else None
        if "FROM groups" in sql:
            return self.has_data
        raise AssertionError(f"unexpected query: {sql}")

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> None:
        self.executed.append((str(stmt), params))


async def test_ensure_test_database_refuses_non_empty_unmarked_and_stamps_fresh() -> None:
    dirty = _FakeConn(marked=False, has_data=True)
    with pytest.raises(pytest.fail.Exception, match="non-empty unmarked"):
        await ensure_test_database(dirty, "ygg", "127.0.0.1:25432/ygg")  # pyright: ignore[reportArgumentType]
    assert dirty.executed == []

    fresh = _FakeConn(marked=False, has_data=False)
    await ensure_test_database(fresh, "ygg", "127.0.0.1:15432/ygg")  # pyright: ignore[reportArgumentType]
    assert len(fresh.executed) == 1
    assert fresh.executed[0][1] == {"k": TEST_DB_MARKER}

    already = _FakeConn(marked=True, has_data=True)
    await ensure_test_database(already, "ygg", "127.0.0.1:15432/ygg")  # pyright: ignore[reportArgumentType]
    assert already.executed == []

    named_test = _FakeConn(marked=False, has_data=True)
    await ensure_test_database(named_test, "ygg_test", "127.0.0.1:5432/ygg_test")  # pyright: ignore[reportArgumentType]
    assert named_test.executed == []
