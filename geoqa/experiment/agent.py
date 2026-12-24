"""Experiment Agent: validates a spec, fetches its data from the Data Agent and runs the method."""

from collections.abc import Mapping, Sequence
from typing import Any

from geoqa.contracts.data import DataAgent, QueryResult, QuerySpec
from geoqa.contracts.experiment import ExperimentResult, SpecBase, spec_adapter
from geoqa.experiment.methods import METHODS, Method


class ExperimentRunner:
    """`ExperimentAgent` over a registry of methods. Holds no state between calls."""

    def __init__(self, data: DataAgent, methods: Sequence[Method] = METHODS):
        """Args:
            data: The Data Agent every query and fetch goes through.
            methods: Methods `run` accepts, with distinct `method` literals.
        """
        self._data = data
        self._methods = {m.spec: m for m in methods}
        self._adapter = spec_adapter([m.spec for m in methods])

    def spec_schema(self) -> dict[str, Any]:
        return self._adapter.json_schema()

    def run(self, spec: Mapping[str, Any]) -> ExperimentResult:
        """Validates `spec`, fetches the data its method needs and runs the method.

        Without `data_refs` the runner issues the method's queries. With `data_refs` it
        fetches them instead, one ref per query in the same order and on the same dataset.

        Raises:
            pydantic.ValidationError: `spec` matches no registered method.
            ValueError: `data_refs` do not line up with the method's queries, or the data
                cannot support the spec.
            KeyError: The Data Agent does not know a dataset.
        """
        parsed = self._adapter.validate_python(spec)
        method = self._methods[type(parsed)]
        results = self._load(parsed, method.queries(parsed))
        est = method.estimate(parsed, [r.frame for r in results])
        return ExperimentResult(
            method=parsed.method, spec=parsed.model_dump(mode="json"), estimates=est.estimates,
            ci_level=est.ci_level, diagnostics=est.diagnostics, methodology=est.methodology,
            data_refs=[r.ref for r in results],
        )

    def queries(self, spec: Mapping[str, Any]) -> list[QuerySpec]:
        """The queries `run` would issue for `spec`, without running them.

        Raises:
            pydantic.ValidationError: `spec` matches no registered method.
        """
        parsed = self._adapter.validate_python(spec)
        return self._methods[type(parsed)].queries(parsed)

    def _load(self, spec: SpecBase, queries: list[QuerySpec]) -> list[QueryResult]:
        if not spec.data_refs:
            return [self._data.query(q) for q in queries]
        wanted = [q.dataset for q in queries]
        given = [r.spec.dataset for r in spec.data_refs]
        if given != wanted:
            raise ValueError(f"method {spec.method!r} needs one data_ref per query on datasets {wanted}, got {given}")
        return [self._data.fetch(r) for r in spec.data_refs]
