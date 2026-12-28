# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality metrics for host data.

The scoring layer acquires estimator responses and transfers them to the host
before calling these functions. Sparse host inputs are densified as needed.
"""

from __future__ import annotations

import numpy as np


def _metric(name, value, *, higher=False, unit="dimensionless") -> list[dict]:
    """Build one scalar artifact metric."""
    return [
        {
            "name": name,
            "value": float(value),
            "unit": unit,
            "direction": "higher_is_better" if higher else "lower_is_better",
        }
    ]


def _dense(value) -> np.ndarray:
    """Materialize a host value as a dense NumPy array."""
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value)


def _relative_error(actual, expected) -> float:
    """Compute the Frobenius norm of the error relative to the reference norm."""
    actual = _dense(actual).astype(np.float64, copy=False)
    expected = _dense(expected).astype(np.float64, copy=False)
    if actual.shape != expected.shape:
        raise ValueError(
            f"scoring shape mismatch: {actual.shape} != {expected.shape}"
        )
    if not np.any(expected):
        return np.inf if np.any(actual) else 0.0
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def accuracy(*, y, prediction, parameters):
    """Measure classification accuracy."""
    from sklearn.metrics import accuracy_score

    return _metric(
        "accuracy_score",
        accuracy_score(y, prediction, **parameters),
        higher=True,
    )


def r2(*, y, prediction, parameters):
    """Compute the coefficient of determination for the supplied predictions."""
    from sklearn.metrics import r2_score

    multioutput = parameters.get("multioutput")
    if isinstance(multioutput, str) and multioutput == "raw_values":
        raise ValueError("r2 requires a scalar multioutput aggregation")
    return _metric(
        "r2_score",
        r2_score(
            _dense(y),
            _dense(prediction),
            **{"force_finite": False, **parameters},
        ),
        higher=True,
    )


def adjusted_rand(*, y, prediction, parameters):
    """Measure clustering agreement with reference labels."""
    from sklearn.metrics import adjusted_rand_score

    return _metric(
        "adjusted_rand_score",
        adjusted_rand_score(y, prediction, **parameters),
        higher=True,
    )


def reconstruction(*, X, reconstructed, parameters):
    """Compute relative Frobenius reconstruction error."""
    if parameters:
        raise ValueError("reconstruction has no parameters")
    return _metric(
        "relative_reconstruction_error",
        _relative_error(reconstructed, X),
    )


def projection(*, X, Z, parameters):
    """Measure relative distance distortion over sampled pairs of points."""
    pairs = parameters.get("pairs", 1024)
    if set(parameters) - {"pairs"} or not isinstance(pairs, int) or pairs < 1:
        raise ValueError("projection requires a positive pairs count")
    X = _dense(X).astype(np.float64, copy=False)
    Z = _dense(Z).astype(np.float64, copy=False)
    if len(X) != len(Z):
        raise ValueError("projection requires matching sample counts")
    rng = np.random.default_rng(42)
    left = rng.integers(len(X), size=pairs)
    right = (left + rng.integers(1, len(X), size=pairs)) % len(X)
    original = np.linalg.norm(X[left] - X[right], axis=1)
    projected = np.linalg.norm(Z[left] - Z[right], axis=1)
    nonzero = original > 0
    if not np.any(nonzero):
        raise ValueError("projection evaluation requires distinct points")
    return _metric(
        "mean_relative_distance_distortion",
        np.mean(np.abs(projected[nonzero] / original[nonzero] - 1)),
    )


def trustworthiness(*, X, Z, parameters):
    """Measure neighborhood preservation in an embedding."""
    from sklearn.manifold import trustworthiness as score

    return _metric(
        "trustworthiness",
        score(_dense(X), _dense(Z), **parameters),
        higher=True,
    )


def covariance(*, X, covariance, location, parameters):
    """Compute mean Gaussian log likelihood from the mean and covariance."""
    from scipy.linalg import solve_triangular

    if parameters:
        raise ValueError("gaussian_log_likelihood has no parameters")

    X = _dense(X).astype(np.float64, copy=False)
    covariance = _dense(covariance).astype(np.float64, copy=False)
    location = _dense(location)
    features = X.shape[1]
    if location.shape not in ((features,), (1, features)):
        raise ValueError("location must contain one mean per feature")
    if covariance.shape != (features, features):
        raise ValueError("covariance must be square with one row per feature")
    if not np.allclose(covariance, covariance.T, rtol=1e-7, atol=0):
        raise ValueError("covariance is not symmetric")
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance is not positive definite") from exc
    logdet = 2 * np.log(factor.diagonal()).sum()
    whitened = solve_triangular(factor, (X - location).T, lower=True)
    quadratic = np.sum(whitened**2, axis=0)
    value = -0.5 * np.mean(features * np.log(2 * np.pi) + logdet + quadratic)
    return _metric(
        "mean_gaussian_log_likelihood", value, higher=True, unit="nats/sample"
    )


def density(*, log_density, parameters):
    """Compute the mean log density."""
    if parameters:
        raise ValueError("log_density has no parameters")
    values = _dense(log_density)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("log_density requires one value per sample")
    return _metric(
        "mean_log_density",
        values.mean(dtype=np.float64),
        higher=True,
        unit="nats/sample",
    )
