# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the provider for scikit-learn CPU estimators."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..backends import get_backend
from .base import EstimatorConfiguration, EstimatorSpec, Provider

if TYPE_CHECKING:
    from ..suite import ResolvedCase


CATALOG = {
    "KMeans": EstimatorSpec("sklearn.cluster", "KMeans", "scikit-learn"),
    "DBSCAN": EstimatorSpec("sklearn.cluster", "DBSCAN", "scikit-learn"),
    "SpectralClustering": EstimatorSpec(
        "sklearn.cluster", "SpectralClustering", "scikit-learn"
    ),
    "AgglomerativeClustering": EstimatorSpec(
        "sklearn.cluster", "AgglomerativeClustering", "scikit-learn"
    ),
    "EmpiricalCovariance": EstimatorSpec(
        "sklearn.covariance", "EmpiricalCovariance", "scikit-learn"
    ),
    "LedoitWolf": EstimatorSpec(
        "sklearn.covariance", "LedoitWolf", "scikit-learn"
    ),
    "PCA": EstimatorSpec("sklearn.decomposition", "PCA", "scikit-learn"),
    "IncrementalPCA": EstimatorSpec(
        "sklearn.decomposition", "IncrementalPCA", "scikit-learn"
    ),
    "TruncatedSVD": EstimatorSpec(
        "sklearn.decomposition", "TruncatedSVD", "scikit-learn"
    ),
    "GaussianRandomProjection": EstimatorSpec(
        "sklearn.random_projection", "GaussianRandomProjection", "scikit-learn"
    ),
    "SparseRandomProjection": EstimatorSpec(
        "sklearn.random_projection", "SparseRandomProjection", "scikit-learn"
    ),
    "NearestNeighbors": EstimatorSpec(
        "sklearn.neighbors", "NearestNeighbors", "scikit-learn"
    ),
    "KNeighborsClassifier": EstimatorSpec(
        "sklearn.neighbors", "KNeighborsClassifier", "scikit-learn"
    ),
    "KNeighborsRegressor": EstimatorSpec(
        "sklearn.neighbors", "KNeighborsRegressor", "scikit-learn"
    ),
    "KernelDensity": EstimatorSpec(
        "sklearn.neighbors", "KernelDensity", "scikit-learn"
    ),
    "LocalOutlierFactor": EstimatorSpec(
        "sklearn.neighbors", "LocalOutlierFactor", "scikit-learn"
    ),
    "LinearRegression": EstimatorSpec(
        "sklearn.linear_model", "LinearRegression", "scikit-learn"
    ),
    "LogisticRegression": EstimatorSpec(
        "sklearn.linear_model", "LogisticRegression", "scikit-learn"
    ),
    "ElasticNet": EstimatorSpec(
        "sklearn.linear_model", "ElasticNet", "scikit-learn"
    ),
    "Ridge": EstimatorSpec("sklearn.linear_model", "Ridge", "scikit-learn"),
    "Lasso": EstimatorSpec("sklearn.linear_model", "Lasso", "scikit-learn"),
    "KernelRidge": EstimatorSpec(
        "sklearn.kernel_ridge", "KernelRidge", "scikit-learn"
    ),
    "RandomForestClassifier": EstimatorSpec(
        "sklearn.ensemble", "RandomForestClassifier", "scikit-learn"
    ),
    "RandomForestRegressor": EstimatorSpec(
        "sklearn.ensemble", "RandomForestRegressor", "scikit-learn"
    ),
    "TSNE": EstimatorSpec("sklearn.manifold", "TSNE", "scikit-learn"),
    "SpectralEmbedding": EstimatorSpec(
        "sklearn.manifold", "SpectralEmbedding", "scikit-learn"
    ),
    "SVC": EstimatorSpec("sklearn.svm", "SVC", "scikit-learn"),
    "SVR": EstimatorSpec("sklearn.svm", "SVR", "scikit-learn"),
    "LinearSVC": EstimatorSpec("sklearn.svm", "LinearSVC", "scikit-learn"),
    "LinearSVR": EstimatorSpec("sklearn.svm", "LinearSVR", "scikit-learn"),
    "MultinomialNB": EstimatorSpec(
        "sklearn.naive_bayes", "MultinomialNB", "scikit-learn"
    ),
    "BernoulliNB": EstimatorSpec(
        "sklearn.naive_bayes", "BernoulliNB", "scikit-learn"
    ),
    "ComplementNB": EstimatorSpec(
        "sklearn.naive_bayes", "ComplementNB", "scikit-learn"
    ),
    "CategoricalNB": EstimatorSpec(
        "sklearn.naive_bayes", "CategoricalNB", "scikit-learn"
    ),
    "GaussianNB": EstimatorSpec(
        "sklearn.naive_bayes", "GaussianNB", "scikit-learn"
    ),
    "StandardScaler": EstimatorSpec(
        "sklearn.preprocessing", "StandardScaler", "scikit-learn"
    ),
    "MinMaxScaler": EstimatorSpec(
        "sklearn.preprocessing", "MinMaxScaler", "scikit-learn"
    ),
    "MaxAbsScaler": EstimatorSpec(
        "sklearn.preprocessing", "MaxAbsScaler", "scikit-learn"
    ),
    "Normalizer": EstimatorSpec(
        "sklearn.preprocessing", "Normalizer", "scikit-learn"
    ),
    "RobustScaler": EstimatorSpec(
        "sklearn.preprocessing", "RobustScaler", "scikit-learn"
    ),
    "PolynomialFeatures": EstimatorSpec(
        "sklearn.preprocessing", "PolynomialFeatures", "scikit-learn"
    ),
    "Binarizer": EstimatorSpec(
        "sklearn.preprocessing", "Binarizer", "scikit-learn"
    ),
    "KBinsDiscretizer": EstimatorSpec(
        "sklearn.preprocessing", "KBinsDiscretizer", "scikit-learn"
    ),
    "PowerTransformer": EstimatorSpec(
        "sklearn.preprocessing", "PowerTransformer", "scikit-learn"
    ),
    "QuantileTransformer": EstimatorSpec(
        "sklearn.preprocessing", "QuantileTransformer", "scikit-learn"
    ),
    "OneHotEncoder": EstimatorSpec(
        "sklearn.preprocessing", "OneHotEncoder", "scikit-learn"
    ),
    "OrdinalEncoder": EstimatorSpec(
        "sklearn.preprocessing", "OrdinalEncoder", "scikit-learn"
    ),
    "LabelEncoder": EstimatorSpec(
        "sklearn.preprocessing", "LabelEncoder", "scikit-learn"
    ),
    "LabelBinarizer": EstimatorSpec(
        "sklearn.preprocessing", "LabelBinarizer", "scikit-learn"
    ),
    "TargetEncoder": EstimatorSpec(
        "sklearn.preprocessing", "TargetEncoder", "scikit-learn"
    ),
    "HDBSCAN": EstimatorSpec("sklearn.cluster", "HDBSCAN", "scikit-learn"),
}


class Defaults:
    """Use scikit-learn's constructor defaults for execution settings."""

    version = 1

    def resources(self) -> dict[str, Any]:
        """Record the CPU budget visible to joblib and native thread settings."""
        import joblib

        return {
            "available_cpus": joblib.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                )
            },
        }

    def resolve(self, case: ResolvedCase) -> dict[str, Any]:
        return {}


class ParallelDefaults(Defaults):
    """Use all available workers for select estimator operations."""

    settings = {
        ("HDBSCAN", "fit_predict"): {"n_jobs": -1},
        ("RandomForestClassifier", "fit"): {"n_jobs": -1},
        ("RandomForestRegressor", "fit"): {"n_jobs": -1},
        ("NearestNeighbors", "kneighbors"): {"n_jobs": -1},
    }

    def resolve(self, case: ResolvedCase) -> dict[str, Any]:
        defaults = self.settings.get((case.estimator, case.operation), {})
        return {k: v for k, v in defaults.items() if k not in case.parameters}


_POLICIES = {"defaults": Defaults(), "parallel-defaults": ParallelDefaults()}


@dataclass(frozen=True)
class SklearnProvider(Provider):
    policy_name: str = "parallel-defaults"

    def configure(self, policy: str | None) -> SklearnProvider:
        if policy is None or policy == self.policy_name:
            return self
        if policy not in _POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        return SklearnProvider(self.backend, self.catalog, policy)

    def run_metadata(self) -> dict[str, Any]:
        policy = _POLICIES[self.policy_name]
        return {
            "policy": {
                "name": self.policy_name,
                "version": policy.version,
                "resources": policy.resources(),
            }
        }

    def validate_case(self, case: ResolvedCase) -> None:
        if "n_jobs" in case.parameters:
            raise ValueError(
                "n_jobs is controlled by the scikit-learn policy; remove from case parameters"
            )

    def configure_estimator(
        self, case: ResolvedCase
    ) -> EstimatorConfiguration:
        settings = _POLICIES[self.policy_name].resolve(case)
        return EstimatorConfiguration(
            self.estimator_spec(case.estimator),
            {**case.parameters, **settings},
            {"policy_parameters": settings},
        )


PROVIDER = SklearnProvider(get_backend("cpu"), CATALOG)
