# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define provider bindings and lazy estimator import specifications."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ..backends.base import Backend, InputRepresentation
    from ..suite import ResolvedCase


@dataclass(frozen=True)
class EstimatorSpec:
    """Identify an estimator's import location and distribution package."""

    module: str
    name: str
    package: str


@dataclass(frozen=True)
class EstimatorConfiguration:
    """Serializable provider decision, safe to send to a timeout worker."""

    spec: EstimatorSpec
    parameters: Mapping[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Provider:
    """Bind an estimator catalog to its execution backend."""

    backend: Backend
    catalog: Mapping[str, EstimatorSpec]
    policy_name: str | None = None

    def configure(self, policy: str | None) -> Provider:
        """Select the named policy for one provider run."""
        if policy is not None:
            raise ValueError(f"unknown policy {policy!r}")
        return self

    def run_metadata(self) -> dict[str, Any]:
        return {}

    def validate_case(self, case: ResolvedCase) -> None:
        """Check provider-specific workload constraints."""

    def configure_estimator(
        self, case: ResolvedCase
    ) -> EstimatorConfiguration:
        return EstimatorConfiguration(
            self.estimator_spec(case.estimator), case.parameters
        )

    @contextmanager
    def prepare_estimator(
        self, config: EstimatorConfiguration, runtime: Any
    ) -> Iterator[Callable[[], Any]]:
        """Load once and scope construction and execution to this case."""
        estimator_class = self.backend.load_estimator(config.spec)

        def make_estimator() -> Any:
            return self.backend.construct_estimator(
                estimator_class, dict(config.parameters), runtime
            )

        yield make_estimator

    def convert_data(
        self,
        value: Any,
        *,
        estimator: str,
        role: Literal["X", "y"],
        representation: InputRepresentation,
    ) -> Any:
        """Convert a selected input for the provider's estimator.

        Parameters
        ----------
        value : Any
            Host input data for the selected training or measurement partition.
        estimator : str
            Estimator name.
        role : {"X", "y"}
            Feature or target input.
        representation : {"array", "csr", "dataframe", "series"}
            Requested data representation.
        """
        return self.backend.convert_data(value, representation=representation)

    def estimator_spec(self, estimator: str) -> EstimatorSpec:
        """Resolve an estimator within this provider's catalog."""
        try:
            return self.catalog[estimator]
        except KeyError as exc:
            raise ValueError(
                f"estimator {estimator!r} is not supported by this provider"
            ) from exc
