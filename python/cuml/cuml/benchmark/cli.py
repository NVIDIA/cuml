# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run benchmark suites and save measurement results."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import logging
import re
import sys
from pathlib import Path

from ._runner import (
    DEFAULT_PROVIDER,
    DEFAULT_SUITE,
    BenchmarkRunError,
    _run_plan,
)
from ._selection import case_keywords, select_plan
from .suite import (
    BUILTIN_SUITES,
    SuiteError,
    load_suite_reference,
    suite_profile_names,
)

logger = logging.getLogger("cuml.benchmark")


def _entrypoint() -> list[str]:
    """Preserve standalone execution when launching provider workers."""
    if __package__ == "benchmark":
        return [
            sys.executable,
            str(Path(__file__).with_name("run_benchmarks.py")),
        ]
    return [sys.executable, "-m", "cuml.benchmark"]


def _add_run_arguments(
    parser: argparse.ArgumentParser,
    profile_names: tuple[str, ...] | None = None,
) -> None:
    """Register benchmark options, including suite-specific profile choices."""
    parser.add_argument(
        "--suite",
        default=DEFAULT_SUITE,
        help=(
            "built-in suite name or strict YAML manifest path; built-ins: "
            + ", ".join(sorted(BUILTIN_SUITES))
            + f" (default: {DEFAULT_SUITE})"
        ),
    )
    parser.add_argument(
        "--output",
        help=(
            "output directory for one JSON results file per selected provider; "
            "defaults to a timestamped directory "
            "under .benchmarks/ in the current directory"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume --output directory, retaining successes and retrying failures",
    )
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help=f"run only this suite provider (repeatable; default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument(
        "--_worker", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="PROVIDER=NAME",
        help="select an execution policy for a provider (repeatable across providers)",
    )
    profile_metavar = (
        "{" + ",".join(profile_names) + "}" if profile_names else "PROFILE"
    )
    parser.add_argument(
        "--profile",
        metavar=profile_metavar,
        help="profile defined by the selected suite (default: standard)",
    )
    parser.add_argument(
        "-k",
        default="",
        metavar="EXPRESSION",
        help="select cases by case-insensitive substrings with and/or/not and parentheses",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="list resolved selected cases without running benchmarks or writing output",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="report every warmup and measurement repetition",
    )


def _output_suite_name(suite) -> str:
    """Return a filename-safe suite name."""
    path = str(suite.path)
    name = (
        path.removeprefix("builtin:")
        if path.startswith("builtin:")
        else suite.name
    )
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-_").lower()
    return slug or "benchmark"


def default_output_path(suite, now: dt.datetime | None = None) -> Path:
    """Return an unused timestamped output directory under .benchmarks/.

    Parameters
    ----------
    suite : SuitePlan
        Suite used to name the output directory.
    now : datetime, optional
        Timestamp to use; defaults to the current UTC time.
    """
    timestamp = (now or dt.datetime.now(dt.timezone.utc)).astimezone(
        dt.timezone.utc
    )
    stem = (
        f"{_output_suite_name(suite)}-{suite.profile_name}-"
        f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    )
    output_root = Path.cwd() / ".benchmarks"
    candidate = output_root / stem
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{stem}-{suffix}"
        suffix += 1
    return candidate


def _suite_aware_parser(argv: list[str]) -> argparse.ArgumentParser:
    """Discover dynamic profiles only for benchmark execution commands."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--suite", default=DEFAULT_SUITE)
    probed, _ = probe.parse_known_args(argv)
    try:
        return _parser(suite_profile_names(probed.suite))
    except SuiteError:
        # Full parsing and suite loading below report invalid manifests.
        return _parser()


def _parser(profile_names: tuple[str, ...] | None = None):
    """Build real subcommands without loading a suite or preparing providers."""
    parser = argparse.ArgumentParser(
        prog=" ".join(_entrypoint())
        if __package__ == "benchmark"
        else "python -m cuml.benchmark",
        epilog="Benchmark options without a subcommand are accepted as 'run'.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run benchmark workloads")
    _add_run_arguments(run, profile_names)
    run.set_defaults(handler=_run_main, command_parser=run)
    compare = commands.add_parser("compare", help="compare recorded artifacts")
    _add_compare_arguments(compare)
    compare.set_defaults(handler=_compare_main)
    return parser


@contextlib.contextmanager
def _console_logging(verbose: bool):
    """Configure only benchmark output, restoring caller settings afterward."""
    target = logging.getLogger("cuml.benchmark")
    handlers, level, propagate = (
        target.handlers,
        target.level,
        target.propagate,
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    target.handlers = [handler]
    target.setLevel(logging.DEBUG if verbose else logging.INFO)
    target.propagate = False
    try:
        yield
    finally:
        target.handlers = handlers
        target.setLevel(level)
        target.propagate = propagate
        handler.close()


def _collect(plan, selected, expression: str) -> None:
    """Print deterministic selection details without preparing any backends."""
    print(f"Suite: {plan.name}")
    print(f"Profile: {plan.profile_name}")
    print(f"Selection: {expression or '(all)'}")
    selected_runs = {run.provider: run for run in selected.runs}
    for run in plan.runs:
        chosen = selected_runs.get(run.provider)
        cases = chosen.cases if chosen else ()
        print(
            f"\nProvider: {run.provider} — "
            f"{len(cases)} selected / {len(run.cases)} available"
        )
        for case in cases:
            keywords = case_keywords(case)
            print(
                f"  {case.label}  {case.estimator}.{case.operation}  "
                f"dataset={case.dataset}  {'  '.join(keywords[6:])}"
            )
    total = sum(len(run.cases) for run in selected.runs)
    case_word = "case" if total == 1 else "cases"
    provider_word = "provider" if len(selected.runs) == 1 else "providers"
    print(
        f"\nCollected {total} {case_word} "
        f"across {len(selected.runs)} {provider_word}."
    )


def _add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    """Register read-only artifact comparison options."""
    parser.add_argument(
        "artifacts",
        nargs="+",
        help="provider artifact JSON files (at least two)",
    )
    parser.add_argument("--format", choices=["table", "json"], default="table")
    parser.add_argument(
        "--baseline",
        metavar="PATH",
        help="input artifact used as the speedup baseline (default: first artifact)",
    )
    parser.add_argument(
        "-k",
        default="",
        metavar="EXPRESSION",
        help="filter recorded workloads using benchmark keyword expressions",
    )
    parser.set_defaults(command_parser=parser)


def _compare_main(args, argument_values: list[str]) -> int:
    """Compare saved artifacts without loading suites or preparing providers."""
    from .comparison import compare, render_table

    if len(args.artifacts) < 2:
        args.command_parser.error(
            "compare requires at least two artifact files"
        )
    try:
        report = compare(
            args.artifacts, keyword_expression=args.k, baseline=args.baseline
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        from rich.console import Console

        Console().print(render_table(report))
    if not report["comparable_metrics"]:
        print("No comparable quality metrics found.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark command and return its exit status.

    Parameters
    ----------
    argv : list of str, optional
        Command arguments; defaults to sys.argv[1:].
    """
    argument_values = list(sys.argv[1:] if argv is None else argv)
    # Preserve legacy default execution, but let bare --help show subcommands.
    if not argument_values or (
        argument_values[0].startswith("-")
        and argument_values[0] not in {"-h", "--help"}
    ):
        argument_values.insert(0, "run")
    parser = (
        _suite_aware_parser(argument_values[1:])
        if argument_values[0] == "run"
        else _parser()
    )
    args = parser.parse_args(argument_values)
    return args.handler(args, argument_values)


def _run_main(args, argument_values: list[str]) -> int:
    """Execute a parsed benchmark command, including legacy worker calls."""
    parser = args.command_parser
    if args.collect_only and (args.resume or args._worker):
        parser.error(
            "--collect-only cannot be combined with --resume or --_worker"
        )
    if args.resume and not args.output:
        parser.error("--resume requires --output")
    try:
        policies = {}
        for selection in args.policy:
            provider, sep, name = selection.partition("=")
            if not sep or not provider or not name or provider in policies:
                raise SuiteError(
                    f"invalid or duplicate --policy {selection!r}; expected PROVIDER=NAME"
                )
            policies[provider] = name
        suite = load_suite_reference(
            args.suite,
            args.profile,
            args.providers or [DEFAULT_PROVIDER],
            policies,
        )
        selected = select_plan(suite, args.k)
        if args.collect_only:
            _collect(suite, selected, args.k)
            return 0
        omitted = {run.provider for run in suite.runs} - {
            run.provider for run in selected.runs
        }
        suite = selected
        output = (
            Path(args.output).resolve()
            if args.output
            else default_output_path(suite)
        )
        with _console_logging(args.verbose):
            for provider in sorted(omitted):
                logger.info(
                    "Omitting provider %s: no matching cases", provider
                )
            if args._worker:
                if len(suite.runs) != 1 or not args.output:
                    raise SuiteError(
                        "worker requires one provider and an output file"
                    )
                run = suite.runs[0]
                backend = run.provider_spec.backend
                backend.bootstrap_process()
                backend.prepare_process()
                # Import only after backend startup and prerequisite validation.
                from .harness import run_suite

                artifact = run_suite(
                    run,
                    output,
                    [*_entrypoint(), *argument_values],
                    resume=args.resume,
                )
                return int(
                    any(
                        r["outcome"]["status"] == "failed"
                        for r in artifact["results"]
                    )
                )
            try:
                _run_plan(
                    suite,
                    output,
                    resume=args.resume,
                    verbose=args.verbose,
                    entrypoint=_entrypoint(),
                )
            except BenchmarkRunError:
                return 1
            return 0
    except (SuiteError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
