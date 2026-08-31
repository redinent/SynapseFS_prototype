"""
Pytest configuration for the SynapseFS test suite.

`tests/test_suite.py` is a standalone runner, not a pytest module: its `test_*`
functions take positional `(results, fixtures)` arguments, which pytest reads as
fixture requests and reports as 18 collection errors. `pytest tests/` therefore
failed outright unless it was invoked with `--ignore=tests/test_suite.py`, which is
easy to forget and hides everything the runner covers.

It is excluded from collection here and driven as a subprocess by
`test_standalone_suite.py` instead, so a plain `pytest tests/` both works and still
exercises it.
"""

collect_ignore = ["test_suite.py", "generate_fixtures.py"]
