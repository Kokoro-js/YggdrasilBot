"""Loads the shared fixtures (``tests/fixtures.py``) in every process that runs tests."""

from collections.abc import Generator

import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Under pytest-xdist the first process only hands out the tests: it need not import the app, which takes seconds.
    if hasattr(config, "workerinput") or not config.getoption("numprocesses", None):
        config.pluginmanager.import_plugin("tests.fixtures")


@pytest.hookimpl(wrapper=True, tryfirst=True)  # outside pytest's own wrapper, which writes the summary of failures
def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> Generator[None]:
    """The seed of this run's test order, under the summary of failures: ``-q`` hides pytest-randomly's own line."""
    yield
    seed = config.getoption("randomly_seed", None)  # None under ``-p no:randomly``
    if seed is not None:
        terminalreporter.write_line(f"test order: --randomly-seed={seed}")
