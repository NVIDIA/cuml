# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute benchmark suites and record observation artifacts."""

from __future__ import annotations

import copy
import json
import logging
import os
import platform
import socket
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ._subprocess import SubprocessExited, SubprocessTimeout, run_in_subprocess
from ._utils import _failure, _gpu_components, _jsonable, _now, atomic_write
from .backends.base import Backend
from .datasets import DatasetPartitions, generate_data, partition_data
from .providers.base import EstimatorConfiguration, Provider
from .scoring import SCORERS, ScoringContext, score
from .suite import ResolvedCase, Suite, SuiteError, Workload

logger = logging.getLogger("cuml.benchmark")

METHODOLOGY = "cuml-benchmark-observations-v5"
EXTENSION = "com.nvidia.cuml.benchmark"


def _run_record(
    suite: Suite, argv: list[str], configs: list[EstimatorConfiguration]
) -> dict[str, Any]:
    """Collect suite, command, software, and system metadata."""
    cpu = platform.processor() or platform.machine() or "unknown processor"
    return {
        "id": f"urn:uuid:{uuid.uuid4()}",
        "created_at": _now(),
        "methodology": {"id": METHODOLOGY},
        "command": {"argv": argv, "cwd": os.getcwd()},
        "system": {
            "label": socket.gethostname(),
            "components": [
                {
                    "type": "processor",
                    "name": cpu,
                    "count": os.cpu_count() or 1,
                    "attributes": {"platform": platform.platform()},
                },
                *_gpu_components(),
            ],
        },
        "software": {
            "runtimes": [
                {"name": "python", "version": platform.python_version()},
                *suite.provider_spec.backend.software_runtimes(),
            ],
            "packages": suite.provider_spec.backend.software_packages(
                suite.provider_spec.estimator_spec(case.estimator)
                for case in suite.cases
            ),
        },
        "extensions": {
            EXTENSION: {
                "suite": suite.name,
                "suite_path": str(suite.path),
                "profile": suite.profile_name,
                "provider": suite.provider,
                **suite.provider_spec.run_metadata(),
                "execution_plan": [
                    {
                        "case_label": c.label,
                        **config.metadata,
                        "tags": list(c.tags),
                        "warmups": c.warmups,
                        "repetitions": c.repetitions,
                        "timeout_sec": c.timeout_sec,
                        **(
                            {"scoring": c.scoring.descriptor()}
                            if c.scoring
                            else {}
                        ),
                    }
                    for c, config in zip(suite.cases, configs, strict=True)
                ],
            }
        },
    }


def _base_result(
    suite: Suite,
    case: ResolvedCase,
    implementation_record: dict[str, Any],
) -> dict[str, Any]:
    """Build a case result with workload and implementation metadata."""
    workload = case.to_artifact_fields()
    result = {
        "case_label": case.label,
        **workload,
        "parameters": {**workload["parameters"], "effective": {}},
        # Keep this byte-for-byte equivalent to the corresponding run package
        # record. In particular, writing the artifact into a clean checkout
        # must not make result.source.dirty differ from run software metadata.
        "implementation": copy.deepcopy(implementation_record),
        "outcome": {"status": "failed", "last_phase": "preparation"},
        "observations": [],
        "extensions": {
            EXTENSION: {
                "provider": suite.provider,
                "profile": suite.profile_name,
                "timeout_sec": case.timeout_sec,
                "resolved_dataset_parameters": dict(case.dataset_parameters),
                "tags": list(case.tags),
                **(
                    {"scoring": case.scoring.descriptor()}
                    if case.scoring
                    else {}
                ),
            }
        },
    }
    result["id"] = case.workload_id()
    return result


@dataclass(frozen=True)
class _ScoringInputs:
    """Held-out features prepared by the provider and targets kept on the host."""

    X: Any
    y_host: Any


@dataclass(frozen=True)
class _PreparedCase:
    """Store the inputs prepared for a case."""

    fit_args: tuple[Any, ...]
    inference_args: tuple[Any, ...]
    scoring_inputs: _ScoringInputs | None = None


def _prepare_selected_partitions(
    provider: Provider,
    case: ResolvedCase,
    partitions: DatasetPartitions,
    train_roles: tuple[str, ...],
    test_roles: tuple[str, ...],
    client: Any,
) -> dict[tuple[str, str], Any]:
    """Convert selected inputs and materialize them in one backend batch."""
    if case.input_format == "csr":
        x_representation = "csr"
    elif case.dataset == "categorical":
        x_representation = "dataframe"
    else:
        x_representation = "array"

    converted = {}
    for population, inputs, roles in (
        ("train", partitions.train, train_roles),
        ("test", partitions.test, test_roles),
    ):
        for role in roles:
            converted[population, role] = provider.convert_data(
                inputs[role],
                estimator=case.estimator,
                role=role,
                representation=x_representation if role == "X" else "array",
            )
    prepared = provider.backend.prepare_inputs(
        tuple(converted.values()), client
    )
    return dict(zip(converted, prepared, strict=True))


def _prepare_case(
    suite: Suite,
    case: ResolvedCase,
    client: Any = None,
) -> _PreparedCase:
    """Partition host data, then convert and materialize only required inputs."""
    provider = suite.provider_spec
    partitions = partition_data(case, *generate_data(case))

    inference = case.lifecycle == "inference"
    if inference:
        train_roles = case.fit_input_selection
        test_roles = case.input_selection
    else:
        train_roles = case.input_selection
        test_roles = (
            SCORERS[case.scoring.name].input_selection if case.scoring else ()
        )

    prepared = _prepare_selected_partitions(
        provider, case, partitions, train_roles, test_roles, client
    )
    return _PreparedCase(
        fit_args=tuple(prepared["train", role] for role in train_roles),
        inference_args=(
            tuple(prepared["test", role] for role in test_roles)
            if inference
            else ()
        ),
        scoring_inputs=(
            _ScoringInputs(
                X=prepared["test", "X"], y_host=partitions.test["y"]
            )
            if case.scoring
            else None
        ),
    )


def _record_effective_parameters(
    backend: Backend, estimator: Any, result: dict[str, Any]
) -> None:
    """Record the constructed estimator's public parameters once per case."""
    if not result["parameters"]["effective"] and hasattr(
        estimator, "get_params"
    ):
        result["parameters"]["effective"] = _jsonable(
            backend.effective_parameters(estimator)
        )


def _run_observation(
    backend: Backend,
    suite: Suite,
    case: ResolvedCase,
    estimator: Any,
    prepared: _PreparedCase,
    role: str,
    repetition: int,
    sequence: int,
) -> tuple[dict[str, Any], Any]:
    """Measure an operation and return its observation and output for scoring."""
    with backend.instrumentation(suite, role, repetition) as verification:
        backend.synchronize()
        start = time.perf_counter()
        args = (
            prepared.fit_args
            if case.lifecycle == "fit"
            else prepared.inference_args
        )
        output = getattr(estimator, case.operation)(*args)
        backend.synchronize(output)
        elapsed = time.perf_counter() - start
    observation = {
        "id": f"{role}-{repetition}",
        "sequence": sequence,
        "role": role,
        "outcome": copy.deepcopy(verification.failure)
        if verification.failure is not None
        else {"status": "success"},
        "timings": [{"name": "wall_time", "value": elapsed, "unit": "s"}],
        "metrics": [],
        "extensions": dict(verification.extensions),
    }
    return observation, output


def _record_case_failure(
    result: dict[str, Any], exc: Exception, phase: str
) -> None:
    """Append a failed observation and update the case outcome."""
    error = _failure(exc, phase)
    role = "warmup" if phase == "warmup" else "measurement"
    result["observations"].append(
        {
            "id": f"{role}-failed",
            "sequence": len(result["observations"]),
            "role": role,
            "outcome": error,
            "timings": [],
            "metrics": [],
            "extensions": {EXTENSION: {"traceback": traceback.format_exc()}},
        }
    )
    result["outcome"] = error


def _benchmark_case(
    suite: Suite,
    case: ResolvedCase,
    client: Any = None,
    *,
    implementation_record: dict[str, Any],
    config: EstimatorConfiguration,
    report_phase: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run a case's warmups and measurements with failure recording."""
    backend = suite.provider_spec.backend
    result = _base_result(suite, case, implementation_record)
    phase = "preparation"

    def set_phase(value: str) -> None:
        """Update and report the current execution phase."""
        nonlocal phase
        phase = value
        if report_phase is not None:
            report_phase(value)

    try:
        set_phase("preparation")
        result["extensions"][EXTENSION].update(config.metadata)
        with suite.provider_spec.prepare_estimator(
            config, client
        ) as make_estimator:
            prepared = _prepare_case(suite, case, client)
            is_training = case.lifecycle == "fit"
            if not is_training:
                set_phase("setup")
                estimator = make_estimator()
                _record_effective_parameters(backend, estimator, result)
                estimator.fit(*prepared.fit_args)
                backend.synchronize()
            observations = result["observations"]
            for role, count in (
                ("warmup", case.warmups),
                ("measurement", case.repetitions),
            ):
                for repetition in range(count):
                    if is_training:
                        set_phase("setup")
                        estimator = make_estimator()
                        _record_effective_parameters(
                            backend, estimator, result
                        )
                    set_phase(
                        "warmup" if role == "warmup" else "timed_execution"
                    )
                    observation, output = _run_observation(
                        backend,
                        suite,
                        case,
                        estimator,
                        prepared,
                        role,
                        repetition,
                        len(observations),
                    )
                    observations.append(observation)
                    logger.debug(
                        "  %s %d/%d %s in %.3fs",
                        role,
                        repetition + 1,
                        count,
                        "completed"
                        if observation["outcome"]["status"] == "success"
                        else "failed",
                        observation["timings"][0]["value"],
                    )
                    if observation["outcome"]["status"] == "failed":
                        result["outcome"] = copy.deepcopy(
                            observation["outcome"]
                        )
                        return result
                    if role == "measurement" and case.scoring is not None:
                        set_phase("scoring")
                        try:
                            metrics = score(
                                case.scoring,
                                ScoringContext(
                                    estimator=estimator,
                                    output=output,
                                    X=prepared.scoring_inputs.X,
                                    y=prepared.scoring_inputs.y_host,
                                    operation=case.operation,
                                ),
                            )
                            backend.synchronize()
                            observation["metrics"] = metrics
                        except Exception as exc:
                            error = _failure(exc, "scoring")
                            observation["outcome"] = error
                            observation["extensions"].setdefault(
                                EXTENSION, {}
                            )["traceback"] = traceback.format_exc()
                            result["outcome"] = copy.deepcopy(error)
                            return result
                    # Do not retain outputs across repetitions (especially on GPU).
                    del output
            result["outcome"] = {"status": "success"}
            return result
    except Exception as exc:
        _record_case_failure(result, exc, phase)
        return result


def _run_case(
    suite: Suite,
    case: ResolvedCase,
    implementation_record: dict[str, Any],
    config: EstimatorConfiguration,
    client: Any = None,
) -> dict[str, Any]:
    """Execute a case with optional subprocess timeout enforcement."""
    if case.timeout_sec is None:
        return _benchmark_case(
            suite,
            case,
            client,
            implementation_record=implementation_record,
            config=config,
        )
    phase = "process_startup"

    def report_phase(value: str) -> None:
        """Track the worker's latest execution phase."""
        nonlocal phase
        phase = value

    try:
        return run_in_subprocess(
            _benchmark_case,
            args=(suite, case),
            kwargs={
                "implementation_record": implementation_record,
                "config": config,
            },
            timeout=case.timeout_sec,
            report_phase=report_phase,
        )
    except SubprocessTimeout:
        error = _failure(
            TimeoutError(f"Case exceeded {case.timeout_sec:g} seconds"), phase
        )
        error["error"]["type"] = "TimeoutExpired"
    except SubprocessExited as exc:
        error = _failure(
            RuntimeError(f"Case worker exited with code {exc.exitcode}"), phase
        )
    result = _base_result(suite, case, implementation_record)
    result["outcome"] = error
    return result


def _interrupted_result(
    suite: Suite,
    case: ResolvedCase,
    exc: KeyboardInterrupt,
    package_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build a failed case result for a keyboard interruption."""
    spec = suite.provider_spec.estimator_spec(case.estimator)
    package = suite.provider_spec.backend.distribution_name(spec.package)
    result = _base_result(suite, case, package_records[package])
    error = _failure(exc, "interrupted")
    result["outcome"] = error
    result["observations"] = [
        {
            "id": "measurement-interrupted",
            "sequence": 0,
            "role": "measurement",
            "outcome": error,
            "timings": [],
            "metrics": [],
            "extensions": {},
        }
    ]
    return result


def _validate_resume_artifact(
    previous: dict[str, Any],
    current: dict[str, Any],
    expected_case_ids: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Validate resume compatibility and select successful prior results."""
    old_run = previous["run"]
    new_run = current["run"]
    if (
        previous["schema_version"] != 2
        or old_run["methodology"] != new_run["methodology"]
        or old_run["software"] != new_run["software"]
        or old_run["system"] != new_run["system"]
        or old_run["extensions"][EXTENSION] != new_run["extensions"][EXTENSION]
    ):
        raise SuiteError(
            "resume requires matching suite, software, and system metadata"
        )
    if any(
        result["id"] not in expected_case_ids
        or Workload.from_artifact_fields(result).digest() != result["id"]
        for result in previous["results"]
    ):
        raise SuiteError("resume artifact contains incompatible workload IDs")
    retained = [
        r for r in previous["results"] if r["outcome"]["status"] == "success"
    ]
    successful = {r["id"] for r in retained}
    if len(successful) != len(retained):
        raise SuiteError("resume artifact contains duplicate successful cases")
    return retained, successful


def _resume_artifact(
    output: str | Path,
    current: dict[str, Any],
    expected_case_ids: set[str],
) -> tuple[dict[str, Any], set[str]]:
    """Load a compatible artifact and retain its successful cases."""
    try:
        previous = json.loads(Path(output).read_text(encoding="utf-8"))
        retained, successful = _validate_resume_artifact(
            previous, current, expected_case_ids
        )
        previous["results"] = retained
        previous["run"].pop("completed_at", None)
        return previous, successful
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SuiteError(f"unable to resume {output}: {exc}") from exc


def _report_suite_completed(
    suite: Suite,
    output: str | Path,
    artifact: dict[str, Any],
    suite_started: float,
) -> None:
    """Log suite completion counts, elapsed time, and artifact location."""
    if logger.isEnabledFor(logging.INFO):
        passed = sum(
            result["outcome"]["status"] == "success"
            for result in artifact["results"]
        )
        failed = len(artifact["results"]) - passed
        logger.info(
            f"Completed suite {suite.name!r}: {passed} passed, "
            f"{failed} failed in {time.perf_counter() - suite_started:.3f}s; "
            f"artifact: {Path(output).resolve()}"
        )


def run_suite(
    suite: Suite,
    output: str | Path,
    argv: list[str] | None = None,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute a suite and persist its benchmark artifact.

    Parameters
    ----------
    suite : Suite
        Resolved suite to execute.
    output : str or Path
        Destination for the JSON artifact.
    argv : list of str, optional
        Command recorded in metadata; defaults to sys.argv.
    resume : bool, default=False
        Retain successful cases from a compatible existing artifact.
    """
    output = Path(output).absolute()
    if not resume and (output.exists() or output.is_symlink()):
        raise SuiteError(
            f"results already exist at {output}; use --resume or a new output path"
        )
    provider = suite.provider_spec
    configs = [provider.configure_estimator(case) for case in suite.cases]
    artifact = {
        "schema_version": 2,
        "run": _run_record(suite, list(argv or sys.argv), configs),
        "results": [],
    }
    package_records = {
        package["name"]: package
        for package in artifact["run"]["software"]["packages"]
    }
    case_ids = [case.workload_id() for case in suite.cases]
    successful = set()
    if resume:
        artifact, successful = _resume_artifact(
            output, artifact, set(case_ids)
        )
    try:
        atomic_write(output, artifact, overwrite=resume)
    except FileExistsError as exc:
        raise SuiteError(
            f"results already exist at {output}; use --resume or a new output path"
        ) from exc
    suite_started = time.perf_counter()
    total = len(suite.cases)
    logger.info(
        "Running suite %r, profile %r (%d cases)",
        suite.name,
        suite.profile_name,
        total,
    )
    with suite.provider_spec.backend.runtime(suite) as client:
        for index, (case, case_id, config) in enumerate(
            zip(suite.cases, case_ids, configs, strict=True), start=1
        ):
            if case_id in successful:
                logger.info(
                    "[%d/%d] %s.%s: already complete",
                    index,
                    total,
                    case.estimator,
                    case.operation,
                )
                continue
            label = (
                f"{case.estimator}.{case.operation} "
                f"({case.measured_rows}x{case.features})"
            )
            logger.info("[%d/%d] %s: starting", index, total, label)
            case_started = time.perf_counter()
            try:
                package = suite.provider_spec.estimator_spec(
                    case.estimator
                ).package
                package = suite.provider_spec.backend.distribution_name(
                    package
                )
                result = _run_case(
                    suite,
                    case,
                    package_records[package],
                    config,
                    client,
                )
            except KeyboardInterrupt as exc:
                result = _interrupted_result(suite, case, exc, package_records)
                artifact["results"].append(result)
                artifact["run"]["completed_at"] = _now()
                atomic_write(output, artifact)
                logger.error(
                    "[%d/%d] %s: interrupted after %.3fs",
                    index,
                    total,
                    label,
                    time.perf_counter() - case_started,
                )
                raise
            artifact["results"].append(result)
            atomic_write(output, artifact)
            elapsed = time.perf_counter() - case_started
            outcome = result["outcome"]
            if outcome["status"] == "success":
                logger.info(
                    "[%d/%d] %s: success in %.3fs",
                    index,
                    total,
                    label,
                    elapsed,
                )
            else:
                error = outcome.get("error", {})
                logger.error(
                    "[%d/%d] %s: failed in %.3fs during %s: %s: %s",
                    index,
                    total,
                    label,
                    elapsed,
                    outcome.get("last_phase", "unknown"),
                    error.get("type", "Failure"),
                    error.get("message", outcome.get("reason", "unknown")),
                )
    artifact["run"]["completed_at"] = _now()
    atomic_write(output, artifact)
    _report_suite_completed(suite, output, artifact, suite_started)
    return artifact
