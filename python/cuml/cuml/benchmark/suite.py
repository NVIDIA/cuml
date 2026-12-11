# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and resolve benchmark suite manifests and built-in suites."""

from __future__ import annotations

import copy
import importlib.resources
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

from ._hashing import content_hash
from ._serialization import case_artifact_fields
from ._utils import _jsonable
from .datasets import (
    DATA_GENERATOR,
    DATA_SEED,
    resolve_dataset,
    resolve_dtypes,
)
from .providers import PROVIDERS, Provider, get_provider
from .scoring import SCORERS, ScoringSpec

if TYPE_CHECKING:
    from ._schema import CaseManifest, ProfileManifest


class SuiteError(ValueError):
    """Indicate an invalid or unsupported benchmark suite configuration."""

    pass


TRAINING_OPERATIONS = frozenset({"fit", "fit_predict", "fit_transform"})
OPERATIONS = TRAINING_OPERATIONS | frozenset(
    {
        "predict",
        "transform",
        "kneighbors",
        "score_samples",
    }
)
BUILTIN_SUITES = frozenset({"estimators"})


def _manifest_schema() -> ModuleType:
    """Import manifest validation support or report a missing dependency."""
    try:
        from . import _schema
    except ModuleNotFoundError as exc:
        if exc.name != "msgspec":
            raise
        raise SuiteError(
            "Benchmark suite validation requires msgspec with YAML support. "
            "Install it with `conda install -c conda-forge msgspec-yaml` or "
            "`python -m pip install 'msgspec[yaml]'`."
        ) from exc
    return _schema


def suite_manifest_json_schema() -> dict[str, Any]:
    """Return the JSON Schema for benchmark suite manifests."""
    return _manifest_schema().suite_manifest_json_schema()


def _mapping(value: Any, where: str) -> dict[str, Any]:
    """Validate that a manifest value is a mapping."""
    if not isinstance(value, dict):
        raise SuiteError(f"{where} must be a mapping")
    return value


def _load_suite_document(suite_path: Path) -> Any:
    """Decode a typed YAML suite with actionable loading errors."""
    schema = _manifest_schema()
    try:
        return schema.msgspec.yaml.decode(
            suite_path.read_text(encoding="utf-8"), type=schema.SuiteManifest
        )
    except ImportError as exc:
        raise SuiteError(
            "YAML benchmark suites require msgspec with YAML support. "
            "Install it with `conda install -c conda-forge msgspec-yaml` or "
            "`python -m pip install 'msgspec[yaml]'`."
        ) from exc
    except schema.msgspec.ValidationError as exc:
        raise SuiteError(f"invalid suite {suite_path}: {exc}") from exc
    except (OSError, UnicodeError, schema.msgspec.DecodeError) as exc:
        raise SuiteError(f"unable to load suite {suite_path}: {exc}") from exc


@dataclass(frozen=True, kw_only=True)
class Workload:
    """Store identity-bearing workload fields; nested values are read-only by convention."""

    algorithm: str
    dataset: Mapping[str, Any]
    operation: Mapping[str, str]
    dimensions: tuple[Mapping[str, Any], ...]
    data_type: str
    selection: tuple[str, ...]
    parameters: Mapping[str, Any]

    def digest(self) -> str:
        """Return the workload's canonical, algorithm-prefixed SHA-256 digest."""
        return content_hash(
            {
                "identity_schema": "benchmark-result-case-v1",
                "algorithm": self.algorithm,
                "dataset": self.dataset,
                "operation": self.operation,
                "input": {
                    "dimensions": self.dimensions,
                    "data_type": self.data_type,
                    "selection": self.selection,
                },
                "parameters": self.parameters,
            }
        )

    @classmethod
    def from_artifact_fields(cls, result: Mapping[str, Any]) -> Workload:
        """Reconstruct identity from persisted workload descriptors.

        Parameters
        ----------
        result : Mapping
            Artifact result containing workload fields and declared parameters.
        """
        return cls(
            algorithm=result["algorithm"],
            dataset=result["dataset"],
            operation=result["operation"],
            dimensions=tuple(result["input"]["dimensions"]),
            data_type=result["input"]["data_type"],
            selection=tuple(result["input"]["selection"]),
            parameters=result["parameters"]["declared"],
        )


@dataclass(frozen=True, kw_only=True)
class ResolvedCase:
    """Store validated workload settings and execution counts for one case."""

    estimator: str
    dataset: str
    operation: str
    generated_rows: int
    training_rows: int
    test_rows: int
    measured_rows: int
    features: int
    parameters: dict[str, Any]
    dataset_parameters: dict[str, Any]
    dtypes: dict[str, str]
    input_format: str
    input_selection: tuple[str, ...]
    fit_input_selection: tuple[str, ...] | None
    warmups: int
    repetitions: int
    timeout_sec: float | None
    tags: tuple[str, ...] = ()
    scoring: ScoringSpec | None = None

    @property
    def lifecycle(self) -> Literal["fit", "inference"]:
        """Return the operation's fitting or inference lifecycle."""
        return "fit" if self.operation in TRAINING_OPERATIONS else "inference"

    def to_artifact_fields(self) -> dict[str, Any]:
        """Serialize the case's workload fields for a result artifact."""
        return case_artifact_fields(self)

    def workload(self) -> Workload:
        """Return this case's workload, excluding execution settings."""
        dataset_parameters = {
            **self.dataset_parameters,
            "dtypes": self.dtypes,
            "input_format": self.input_format,
        }
        if self.lifecycle == "inference":
            dataset_parameters.update(
                train_rows=self.training_rows,
                inference_rows=self.measured_rows,
                partition="disjoint-contiguous-v1",
                fit_input_selection=list(self.fit_input_selection),
            )
        elif self.test_rows:
            dataset_parameters.update(
                train_rows=self.training_rows,
                test_rows=self.test_rows,
                partition="disjoint-contiguous-v1",
            )
        return Workload(
            algorithm=self.estimator,
            dataset={
                "name": self.dataset,
                "kind": "generated",
                "parameters": dataset_parameters,
                "generator": DATA_GENERATOR,
                "fingerprint": None,
                "random_seed": DATA_SEED,
            },
            operation={"name": self.operation, "lifecycle": self.lifecycle},
            dimensions=(
                {"name": "rows", "size": self.measured_rows},
                {"name": "features", "size": self.features},
            ),
            data_type=self.dtypes[
                "y" if self.input_selection == ("y",) else "X"
            ],
            selection=self.input_selection,
            parameters=_jsonable(self.parameters),
        )

    def workload_id(self) -> str:
        """Return the workload identifier, excluding provider and execution settings."""
        return self.workload().digest()

    @property
    def label(self) -> str:
        """Return a compact label derived from the workload identifier."""
        digest = self.workload_id()
        return f"case-{digest.removeprefix('sha256:')[:20]}"


def resolve_case(
    request: dict[str, Any], profile: dict[str, Any]
) -> ResolvedCase:
    """Validate and resolve a case request using profile settings.

    Parameters
    ----------
    request : dict
        Case manifest fields.
    profile : dict
        Execution counts, size scale, and timeout settings.
    """
    schema = _manifest_schema()
    try:
        item = schema.convert_case(_mapping(request, "case request"))
        settings = schema.convert_profile(_mapping(profile, "profile request"))
    except schema.msgspec.ValidationError as exc:
        raise SuiteError(f"invalid case or profile request: {exc}") from exc
    return _resolve_case(item, settings)


def _resolve_case(
    request: CaseManifest, profile: ProfileManifest
) -> ResolvedCase:
    """Resolve typed case and profile settings into a validated workload."""
    schema = _manifest_schema()
    if len(set(request.tags)) != len(request.tags):
        raise SuiteError("duplicate tags")
    if request.operation not in OPERATIONS:
        raise SuiteError(f"invalid operation {request.operation!r}")
    is_fit = request.operation in TRAINING_OPERATIONS
    dataset = request.dataset
    shape = dataset.shape
    # TODO: remove after a brief migration period.
    if shape.rows is not schema.msgspec.UNSET:
        replacement = "train_rows" if is_fit else "test_rows"
        raise SuiteError(
            "dataset.shape.rows is no longer supported; "
            f"replace it with dataset.shape.{replacement} for this operation. "
            "Specify train_rows for fitting data and test_rows for held-out "
            "inference or evaluation data."
        )
    if is_fit and request.fit_input_selection is not None:
        raise SuiteError(
            "fit_input_selection is only valid for inference operations"
        )
    if not is_fit and request.fit_input_selection is None:
        raise SuiteError(
            "fit_input_selection is required for inference operations"
        )
    for name in ("input_selection", "fit_input_selection"):
        value = getattr(request, name)
        if name == "fit_input_selection" and value is None:
            continue
        if value not in [["X"], ["y"], ["X", "y"]]:
            raise SuiteError(f"{name} must be X, y, or X followed by y")

    train_count, test_count = shape.train_rows, shape.test_rows
    if train_count is schema.msgspec.UNSET:
        raise SuiteError("train_rows is required")
    if test_count is None and (not is_fit or request.scoring is not None):
        raise SuiteError(
            "test_rows is required for inference or scored fitting"
        )
    training_rows = max(32, round(train_count * profile.size_scale))
    test_rows = (
        max(32, round(test_count * profile.size_scale))
        if test_count is not None
        else 0
    )
    measured_rows = training_rows if is_fit else test_rows
    generated_rows = training_rows + test_rows
    scoring = None
    if request.scoring is not None:
        requested = request.scoring
        if requested.name not in SCORERS:
            raise SuiteError(f"unknown scorer {requested.name!r}")
        scorer = SCORERS[requested.name]
        if not is_fit and request.input_selection != list(
            scorer.input_selection
        ):
            raise SuiteError(
                "prediction scoring requires input_selection: [X]"
            )
        if request.operation not in scorer.operations:
            raise SuiteError(
                f"scorer {requested.name!r} does not support {request.operation!r}"
            )
        scoring = ScoringSpec(
            requested.name,
            copy.deepcopy(requested.parameters),
            test_rows,
        )
    dtype = dataset.dtype
    if isinstance(dtype, schema.DtypeMapping):
        dtype = {"X": dtype.X, "y": dtype.y}
    try:
        parameters = resolve_dataset(
            dataset.generator,
            shape.features,
            dataset.parameters,
            dtype,
            dataset.format,
        )
    except ValueError as exc:
        raise SuiteError(f"dataset: {exc}") from exc
    return ResolvedCase(
        estimator=request.estimator,
        tags=tuple(request.tags),
        scoring=scoring,
        dataset=dataset.generator,
        operation=request.operation,
        generated_rows=generated_rows,
        training_rows=training_rows,
        test_rows=test_rows,
        measured_rows=measured_rows,
        features=shape.features,
        parameters=copy.deepcopy(request.parameters),
        dataset_parameters=copy.deepcopy(parameters),
        dtypes=resolve_dtypes(dtype),
        input_format=dataset.format,
        input_selection=tuple(request.input_selection),
        fit_input_selection=None
        if request.fit_input_selection is None
        else tuple(request.fit_input_selection),
        warmups=profile.warmups,
        repetitions=profile.repetitions,
        timeout_sec=profile.timeout_sec
        if request.timeout_sec is schema.msgspec.UNSET
        else request.timeout_sec,
    )


@dataclass(frozen=True)
class Suite:
    """Store one provider's resolved workloads and execution profile."""

    path: str | Path
    name: str
    provider: str
    profile_name: str
    cases: tuple[ResolvedCase, ...]
    policy_name: str | None = None

    @property
    def provider_spec(self) -> Provider:
        """Resolve this run's Python-defined provider."""
        return get_provider(self.provider).configure(self.policy_name)


@dataclass(frozen=True)
class SuitePlan:
    """Store a suite's selected, ordered single-provider runs."""

    path: str | Path
    name: str
    profile_name: str
    runs: tuple[Suite, ...]
    keyword_expression: str = ""


def _providers(values: list[str], where: str) -> None:
    """Reject unknown and duplicate provider declarations."""
    if len(set(values)) != len(values):
        raise SuiteError(f"{where}: duplicate providers")
    for value in values:
        if value not in PROVIDERS:
            raise SuiteError(f"{where}: invalid provider {value!r}")


def load_suite(
    path: str | Path,
    profile: str | None = None,
    providers: list[str] | None = None,
    policies: Mapping[str, str] | None = None,
) -> SuitePlan:
    """Load and validate a suite manifest for the selected profile.

    Parameters
    ----------
    path : str or Path
        YAML suite manifest path.
    profile : str, optional
        Profile name; defaults to standard.
    providers : list of str, optional
        Subset of declared providers; defaults to all in manifest order.
    policies : mapping, optional
        Policy name for each provider to configure.
    """
    suite_path = Path(path).resolve()
    manifest = _load_suite_document(suite_path)
    _providers(manifest.providers, "suite")
    declared = manifest.providers
    selected = declared if providers is None else providers
    _providers(selected, "selection")
    if not selected or not set(selected) <= set(declared):
        raise SuiteError(
            "selection must be a nonempty subset of suite providers"
        )
    selected = [name for name in declared if name in selected]
    policies = dict(policies or {})
    for provider in policies.keys() - set(selected):
        raise SuiteError(
            f"policy specified for unselected provider {provider!r}"
        )
    configured = {}
    for provider in selected:
        try:
            configured[provider] = get_provider(provider).configure(
                policies.get(provider)
            )
        except ValueError as exc:
            raise SuiteError(f"{provider}: {exc}") from exc
    profile_name = profile or "standard"
    if profile_name not in manifest.profiles:
        available = ", ".join(sorted(manifest.profiles))
        raise SuiteError(
            f"unknown profile {profile_name!r}; available profiles: {available}"
        )
    profile_data = manifest.profiles[profile_name]
    resolved = {name: [] for name in selected}
    seen = {name: set() for name in selected}
    for index, item in enumerate(manifest.cases):
        where = f"case {index}"
        applicable = item.providers or declared
        _providers(applicable, where)
        if not set(applicable) <= set(declared):
            raise SuiteError(
                f"{where}: providers must be a subset of the suite"
            )
        try:
            case = _resolve_case(item, profile_data)
        except SuiteError as exc:
            raise SuiteError(f"{where}: {exc}") from exc
        for provider in selected:
            if provider not in applicable:
                continue
            provider_spec = configured[provider]
            if case.estimator not in provider_spec.catalog:
                raise SuiteError(
                    f"{where}: estimator {case.estimator!r} is incompatible with {provider!r}"
                )
            try:
                provider_spec.validate_case(case)
            except ValueError as exc:
                raise SuiteError(f"{where}: {exc}") from exc
            case_id = case.workload_id()
            if case_id in seen[provider]:
                raise SuiteError(
                    f"{where}: duplicate case identity {case_id!r}"
                )
            seen[provider].add(case_id)
            resolved[provider].append(case)
    runs = []
    for provider, cases in resolved.items():
        if not cases:
            raise SuiteError(f"provider {provider!r} has no applicable cases")
        try:
            provider_spec = configured[provider]
            provider_spec.backend.validate_profile(
                profile_name, profile_data.warmups
            )
        except SuiteError as exc:
            raise SuiteError(
                f"{provider}, profile {profile_name!r}: {exc}"
            ) from exc
        runs.append(
            Suite(
                suite_path,
                manifest.name,
                provider,
                profile_name,
                tuple(cases),
                provider_spec.policy_name,
            )
        )
    return SuitePlan(suite_path, manifest.name, profile_name, tuple(runs))


@contextmanager
def _suite_reference_path(
    reference: str | Path,
) -> Iterator[tuple[Path, str | None]]:
    """Resolve a suite reference to a file path and optional built-in name."""
    reference_text = str(reference)
    builtin_name = reference_text
    if builtin_name in BUILTIN_SUITES and Path(reference_text).parent == Path(
        "."
    ):
        resource = importlib.resources.files(f"{__package__}.suites").joinpath(
            f"{builtin_name}.yaml"
        )
        with importlib.resources.as_file(resource) as resource_path:
            yield resource_path, builtin_name
    else:
        yield Path(reference).resolve(), None


def suite_profile_names(reference: str | Path) -> tuple[str, ...]:
    """Return the sorted profile names defined by a suite.

    Parameters
    ----------
    reference : str or Path
        Built-in suite name or YAML manifest path.
    """
    with _suite_reference_path(reference) as (suite_path, _):
        manifest = _load_suite_document(suite_path)
    return tuple(sorted(manifest.profiles))


def load_suite_reference(
    reference: str | Path,
    profile: str | None = None,
    providers: list[str] | None = None,
    policies: Mapping[str, str] | None = None,
) -> SuitePlan:
    """Load a built-in suite or manifest for the selected profile.

    Parameters
    ----------
    reference : str or Path
        Built-in suite name or YAML manifest path.
    profile : str, optional
        Profile name; defaults to standard.
    providers : list of str, optional
        Subset of declared providers; defaults to all in manifest order.
    policies : mapping, optional
        Policy name for each provider to configure.
    """
    with _suite_reference_path(reference) as (suite_path, builtin_name):
        suite = load_suite(suite_path, profile, providers, policies)
    if builtin_name is not None:
        path = f"builtin:{builtin_name}"
        return replace(
            suite,
            path=path,
            runs=tuple(replace(run, path=path) for run in suite.runs),
        )
    return suite
