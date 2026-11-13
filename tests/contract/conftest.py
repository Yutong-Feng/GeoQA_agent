"""Implementations the DataAgent conformance suite runs against.

To check another implementation, add a zero-argument factory to `IMPLEMENTATIONS`. The
suite reads datasets from the agent's own catalog, so it needs no implementation-specific
specs. It expects at least one dataset with a time field holding two or more distinct
times, and one vector dataset with two or more features at different places, and skips
the tests that need a dataset the catalog lacks.
"""

import pytest

from tests.fakes import FakeDataAgent

IMPLEMENTATIONS = {
    "fake": FakeDataAgent.from_fixtures,
}


@pytest.fixture(params=sorted(IMPLEMENTATIONS))
def data_agent(request):
    return IMPLEMENTATIONS[request.param]()
