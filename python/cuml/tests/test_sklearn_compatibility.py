#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import numpy as np
import pandas as pd
import pytest
import sklearn
from nvforest import GPUForestInferenceClassifier, GPUForestInferenceRegressor
from sklearn.datasets import make_blobs
from sklearn.metrics.pairwise import linear_kernel
from sklearn.utils import estimator_checks

from cuml.cluster import (
    DBSCAN,
    HDBSCAN,
    AgglomerativeClustering,
    KMeans,
    SpectralClustering,
)
from cuml.cluster.hdbscan.hdbscan import _HDBSCANState
from cuml.compose import ColumnTransformer
from cuml.covariance import EmpiricalCovariance, LedoitWolf
from cuml.decomposition import PCA, IncrementalPCA, TruncatedSVD
from cuml.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from cuml.feature_extraction.text import (
    CountVectorizer,
    HashingVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)
from cuml.kernel_ridge import KernelRidge
from cuml.linear_model import (
    ElasticNet,
    Lars,
    Lasso,
    LinearRegression,
    LogisticRegression,
    MBSGDClassifier,
    MBSGDRegressor,
    Ridge,
)
from cuml.manifold import TSNE, UMAP, SpectralEmbedding
from cuml.multiclass import OneVsOneClassifier, OneVsRestClassifier
from cuml.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)
from cuml.neighbors import (
    KernelDensity,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LocalOutlierFactor,
    NearestNeighbors,
)
from cuml.neighbors.nearest_neighbors import RBCIndex
from cuml.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    KernelCenterer,
    LabelBinarizer,
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    MissingIndicator,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SimpleImputer,
    StandardScaler,
    TargetEncoder,
)
from cuml.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
)
from cuml.svm import SVC, SVR, LinearSVC, LinearSVR
from cuml.testing.utils import get_all_base_subclasses

# Skip these tests as parameterize_with_checks does not support
# strict_xfail in older versions of scikit-learn.
pytest.importorskip("sklearn", minversion="1.8")


ESTIMATORS = [
    GaussianRandomProjection(n_components=2),
    SparseRandomProjection(n_components=2),
    DBSCAN(),
    HDBSCAN(),
    AgglomerativeClustering(),
    KernelRidge(),
    GaussianNB(),
    ComplementNB(),
    CategoricalNB(),
    BernoulliNB(),
    MultinomialNB(),
    UMAP(n_neighbors=5),
    TSNE(),
    SpectralEmbedding(),
    TruncatedSVD(),
    IncrementalPCA(),
    PCA(),
    SVR(),
    SVC(),
    LinearSVR(),
    LinearSVC(),
    NearestNeighbors(),
    KNeighborsRegressor(),
    KNeighborsClassifier(),
    KernelDensity(),
    LocalOutlierFactor(),
    LocalOutlierFactor(novelty=True),
    EmpiricalCovariance(),
    LedoitWolf(),
    Lars(),
    Ridge(),
    ElasticNet(),
    Lasso(),
    LinearRegression(),
    MBSGDClassifier(),
    MBSGDRegressor(),
    IsolationForest(),
    RandomForestClassifier(),
    RandomForestRegressor(),
    KMeans(),
    SpectralClustering(),
    LogisticRegression(),
    StandardScaler(),
    OneHotEncoder(),
    OrdinalEncoder(),
    CountVectorizer(),
    HashingVectorizer(),
    TfidfVectorizer(),
    TfidfTransformer(),
    LabelEncoder(),
    LabelBinarizer(),
    TargetEncoder(multi_feature_mode="independent"),
    OneVsRestClassifier(GaussianNB()),
    OneVsOneClassifier(GaussianNB()),
]


_MODULE_TO_IGNORE = {
    "dask",
    "accel",
    "solvers",
    "explainer",
    "fil",
    "experimental",
    "benchmark",
    "tests",
}


def _all_cuml_estimators():
    """Discover all public cuml estimator classes (subclasses of Base)."""
    return {
        cls
        for cls in get_all_base_subclasses().values()
        if not (cls.__name__.endswith("MG") or "Base" in cls.__name__)
        and not getattr(cls, "__abstractmethods__", None)
        and not any(
            part in _MODULE_TO_IGNORE for part in cls.__module__.split(".")
        )
    }


EXCLUDED = {
    # Preprocessing (vendored sklearn)
    MinMaxScaler: "Vendored sklearn preprocessing, not yet tested",
    MaxAbsScaler: "Vendored sklearn preprocessing, not yet tested",
    RobustScaler: "Vendored sklearn preprocessing, not yet tested",
    Normalizer: "Vendored sklearn preprocessing, not yet tested",
    Binarizer: "Vendored sklearn preprocessing, not yet tested",
    KernelCenterer: "Vendored sklearn preprocessing, not yet tested",
    PolynomialFeatures: "Vendored sklearn preprocessing, not yet tested",
    PowerTransformer: "Vendored sklearn preprocessing, not yet tested",
    QuantileTransformer: "Vendored sklearn preprocessing, not yet tested",
    KBinsDiscretizer: "Vendored sklearn preprocessing, not yet tested",
    SimpleImputer: "Vendored sklearn preprocessing, not yet tested",
    MissingIndicator: "Vendored sklearn preprocessing, not yet tested",
    FunctionTransformer: "Vendored sklearn preprocessing, not yet tested",
    # Compose
    ColumnTransformer: "Vendored __init__ defaults transformers=None, breaking set_params/get_params",
}


XFAILS = {
    KMeans: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
    },
    LogisticRegression: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
        "check_sample_weight_equivalence_on_sparse_data": "Sample weights not equal to repeating data",
        "check_class_weight_classifiers": "LogisticRegression does not handle class weights properly",
    },
    Ridge: {
        "check_non_transformer_estimators_n_iter": "Ridge `n_iter_` may be `None`",
    },
    RandomForestClassifier: {
        "check_sample_weight_equivalence_on_dense_data": (
            "RandomForest uses quantile-binned splits, so sample weighting is "
            "not equivalent to duplicating rows"
        ),
    },
    RandomForestRegressor: {
        "check_sample_weight_equivalence_on_dense_data": (
            "RandomForest uses quantile-binned splits, so sample weighting is "
            "not equivalent to duplicating rows"
        ),
    },
    LinearSVC: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
    },
    LinearSVR: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
    },
    SVC: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
        "check_sample_weight_equivalence_on_sparse_data": "Sample weights not equal to repeating data",
    },
    SVR: {
        "check_sample_weight_equivalence_on_dense_data": "Sample weights not equal to repeating data",
        "check_sample_weight_equivalence_on_sparse_data": "Sample weights not equal to repeating data",
    },
    TSNE: {
        "check_dont_overwrite_parameters": "TSNE only supports n_components = 2",
        "check_methods_sample_order_invariance": "TSNE results depend on sample order",
        "check_methods_subset_invariance": "TSNE results depend on data subset",
        "check_fit2d_predict1d": "TSNE only supports n_components = 2",
    },
    UMAP: {
        "check_transformer_data_not_an_array": (
            "UMAP does not have consistent fit_transform and transform outputs"
        ),
        "check_methods_sample_order_invariance": "UMAP results depend on sample order",
        "check_transformer_general": "UMAP does not have consistent fit_transform and transform outputs",
        "check_methods_subset_invariance": "UMAP results depend on data subset",
        "check_transformer_preserve_dtypes": "UMAP returns float32 embeddings",
    },
    LocalOutlierFactor: {
        "check_outliers_train": "LocalOutlierFactor returns float32 scores",
        "check_outliers_train(readonly_memmap=True)": (
            "LocalOutlierFactor returns float32 scores"
        ),
    },
    Lasso: {
        "check_sample_weight_equivalence_on_sparse_data": "Sample weights not equal to repeating data",
    },
    ElasticNet: {
        "check_sample_weight_equivalence_on_sparse_data": "Sample weights not equal to repeating data",
    },
    StandardScaler: {
        "check_no_attributes_set_in_init": "Vendored __init__ sets copy/with_mean/with_std as attributes",
        "check_do_not_raise_errors_in_init_or_set_params": "StandardScaler(**params) raises an exception",
    },
    TargetEncoder: {
        "check_dont_overwrite_parameters": "Fitted attributes without a leading/trailing `_` used",
    },
}


# Sanity check that xfails listed have at least one estimator instance
if missing := set(XFAILS).difference((type(est) for est in ESTIMATORS)):
    raise ValueError(
        f"xfails defined for {missing}, but that estimator isn't tested!"
    )


@estimator_checks.parametrize_with_checks(
    ESTIMATORS,
    expected_failed_checks=lambda est: XFAILS.get(type(est), {}),
    xfail_strict=True,
)
@pytest.mark.filterwarnings(
    "ignore:ValueError occurred during set_params.*:UserWarning"
)
@pytest.mark.filterwarnings(
    "ignore:TypeError occurred during set_params.*:UserWarning"
)
@pytest.mark.filterwarnings(
    "ignore:perplexity.*should be less than n_samples.*:UserWarning"
)
@pytest.mark.filterwarnings(
    "ignore:Estimator's parameters changed after set_params raised ValueError:UserWarning"
)
@pytest.mark.filterwarnings("ignore:Changing solver to 'svd'.*:UserWarning")
@pytest.mark.filterwarnings("ignore:The number of bins.*:UserWarning")
@pytest.mark.filterwarnings(
    "ignore:n_neighbors.*is greater than the total number of samples.*:UserWarning"
)
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_sklearn_compatible_estimator(estimator, check, monkeypatch):
    check_name = estimator_checks._get_check_estimator_ids(check)

    if isinstance(estimator, RandomForestRegressor) and (
        check_name == "check_regressor_data_not_an_array"
    ):
        pytest.skip(
            "Predictions from repeated fits are nondeterministic; see "
            "https://github.com/NVIDIA/cuml/issues/8457"
        )

    if (
        isinstance(estimator, SpectralEmbedding)
        and check_name == "check_f_contiguous_array_estimator"
    ):
        pytest.skip(
            "SpectralEmbedding may fail on the input used in this test; "
            "see https://github.com/NVIDIA/cuml/issues/8782"
        )

    if check_name == "check_estimator_internal_state_unchanged_by_inference":
        # sklearn #34729 pickles each attribute separately for diagnostics,
        # bypassing the estimator's __getstate__. Keep its whole-estimator
        # comparison and represent just the opaque GPU objects by identity.
        # Their serializable model state is already captured by __getstate__.
        # This workaround can ideally be dropped once all supported versions
        # that run this check include the fix for scikit-learn #35592.
        # https://github.com/scikit-learn/scikit-learn/issues/35592
        opaque_types = (
            RBCIndex,
            _HDBSCANState,
            GPUForestInferenceClassifier,
            GPUForestInferenceRegressor,
        )
        opaque_objects = {}

        class _CuMLStatePickler(estimator_checks._StatePickler):
            def reducer_override(self, obj):
                if isinstance(obj, opaque_types):
                    # Keep objects alive so an ID cannot be reused during the check.
                    key = id(obj)
                    opaque_objects.setdefault(key, obj)
                    return (int, (key,))
                return super().reducer_override(obj)

        monkeypatch.setattr(
            estimator_checks, "_StatePickler", _CuMLStatePickler
        )

    check(estimator)


def test_sklearn_compatible_estimator_coverage():
    all_estimators = _all_cuml_estimators()
    tested = {type(est) for est in ESTIMATORS}
    excluded = set(EXCLUDED)

    overlap = tested & excluded
    assert not overlap, "Estimators both tested and excluded: " + ", ".join(
        c.__name__ for c in sorted(overlap, key=lambda c: c.__name__)
    )

    uncovered = all_estimators - tested - excluded
    assert not uncovered, (
        "Estimators not in ESTIMATORS or EXCLUDED: "
        + ", ".join(
            c.__name__ for c in sorted(uncovered, key=lambda c: c.__name__)
        )
        + ". Add them to ESTIMATORS or EXCLUDED with a reason."
    )

    stale = excluded - all_estimators
    assert not stale, (
        "EXCLUDED contains classes not found by discovery: "
        + ", ".join(
            c.__name__ for c in sorted(stale, key=lambda c: c.__name__)
        )
    )


GET_FEATURE_NAMES_OUT_ESTIMATORS = [
    PCA(),
    IncrementalPCA(),
    TruncatedSVD(n_components=2),
    KMeans(),
    GaussianRandomProjection(n_components=2),
    SparseRandomProjection(n_components=2),
    UMAP(n_components=2),
    TSNE(n_components=2),
    SpectralEmbedding(n_components=2),
    Binarizer(),
    KernelCenterer(),
    MaxAbsScaler(),
    MinMaxScaler(),
    Normalizer(),
    PowerTransformer(),
    QuantileTransformer(n_quantiles=10, subsample=10_000),
    RobustScaler(),
    StandardScaler(),
    OneHotEncoder(),
    OrdinalEncoder(),
    PolynomialFeatures(),
    KBinsDiscretizer(encode="onehot-dense"),
    ColumnTransformer(transformers=[("trans1", PolynomialFeatures(), [0, 1])]),
    SimpleImputer(),
    MissingIndicator(),
    TargetEncoder(multi_feature_mode="independent"),
    CountVectorizer(),
    TfidfVectorizer(),
    TfidfTransformer(),
]

GET_FEATURE_NAMES_OUT_XFAILS = {}


def gen_get_feature_names_out_tests():
    checks = [
        estimator_checks.check_get_feature_names_out_error,
        estimator_checks.check_transformer_get_feature_names_out,
        estimator_checks.check_transformer_get_feature_names_out_pandas,
    ]
    for estimator in GET_FEATURE_NAMES_OUT_ESTIMATORS:
        est_name = type(estimator).__name__
        xfails = GET_FEATURE_NAMES_OUT_XFAILS.get(type(estimator), {})
        for check in checks:
            if (reason := xfails.get(check.__name__)) is not None:
                mark = pytest.mark.xfail(reason=reason, strict=True)
            else:
                mark = ()

            yield pytest.param(
                estimator, check, marks=mark, id=f"{est_name}-{check.__name__}"
            )


@pytest.mark.parametrize(
    "estimator, check", list(gen_get_feature_names_out_tests())
)
def test_sklearn_get_feature_names_out(estimator, check):
    """Apply upstream sklearn `get_feature_names_out` checks to estimators
    in cuml that implement that method.

    Only instances in `GET_FEATURE_NAMES_OUT_ESTIMATORS` are checked. If a
    class implements `get_feature_names_out` and isn't added to this list it
    will be caught by `test_sklearn_get_feature_names_out_coverage`.

    If an estimator fails a specific test, it may be xfailed by adding it
    to `GET_FEATURE_NAMES_OUT_XFAILS`.
    """
    check(estimator.__class__.__name__, estimator)


def test_sklearn_get_feature_names_out_all_estimators_covered():
    supported = {
        c
        for c in _all_cuml_estimators()
        if hasattr(c, "get_feature_names_out")
    }
    tested = {type(est) for est in GET_FEATURE_NAMES_OUT_ESTIMATORS}
    uncovered = supported - tested
    assert not uncovered, (
        f"Estimators implementing `get_feature_names_out` that aren't tested or "
        f"excluded: {', '.join(sorted(c.__name__ for c in uncovered))}"
    )


@pytest.mark.parametrize(
    "transformer",
    [
        est
        for est in GET_FEATURE_NAMES_OUT_ESTIMATORS
        # These estimators only return sparse data, and so can
        # never have index/column names attached to their output
        if not isinstance(
            est, (CountVectorizer, TfidfVectorizer, TfidfTransformer)
        )
    ],
    ids=lambda est: type(est).__name__,
)
def test_transform_inverse_transform_set_index_and_column_names(transformer):
    """Check that `index` and `columns` are properly set on results of:

    - `fit_transform`
    - `transform`
    - `inverse_transform`

    when outputting dataframe objects.
    """
    transformer = sklearn.clone(transformer)
    if hasattr(transformer, "sparse_output"):
        transformer.sparse_output = False
    if hasattr(transformer, "random_state"):
        transformer.random_state = 42

    tags = transformer.__sklearn_tags__()

    X, y = make_blobs(
        n_samples=30,
        centers=[[0, 0, 0], [1, 1, 1]],
        random_state=0,
        n_features=2,
        cluster_std=0.1,
    )
    X -= X.mean(axis=0)
    if tags.input_tags.categorical:
        X = np.round((X - X.min()))
    elif tags.input_tags.positive_only:
        X = X - X.min()
    elif tags.input_tags.pairwise:
        X = linear_kernel(X, X)

    X = pd.DataFrame(
        X,
        columns=[f"C{i}" for i in range(X.shape[1])],
        index=np.arange(X.shape[0]) * 10,
    )
    Xt = None

    if hasattr(transformer, "transform"):
        Xt = transformer.fit(X, y=y).transform(X)
        np.testing.assert_array_equal(
            Xt.columns, transformer.get_feature_names_out()
        )
        np.testing.assert_array_equal(Xt.index, X.index)
    if hasattr(transformer, "fit_transform"):
        Xt = transformer.fit_transform(X, y=y)
        np.testing.assert_array_equal(
            Xt.columns, transformer.get_feature_names_out()
        )
        np.testing.assert_array_equal(Xt.index, X.index)

    assert Xt is not None, (
        "Estimator must implement `transform` and/or `fit_transform"
    )

    if hasattr(transformer, "inverse_transform"):
        X2 = transformer.inverse_transform(Xt)
        np.testing.assert_array_equal(X2.columns, X.columns)
        np.testing.assert_array_equal(X2.index, X.index)
