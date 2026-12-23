"""What all tests of the simulation share.

    python -m pytest test/sim -m "not slow"      the quick ones, while you work
    python -m pytest test/sim                    all of them, before a merge
"""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes a second or more; -m 'not slow' leaves it out")
