# SPDX-FileCopyrightText: Copyright (c) 2019-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cudf
import cupy as cp
import numpy as np
import pytest
import scipy.sparse
import sklearn.linear_model
from hypothesis import assume, example, given
from hypothesis import strategies as st
from hypothesis import target
from sklearn.linear_model import LinearRegression as skLinearRegression
from sklearn.model_selection import train_test_split

import cuml
from cuml import LinearRegression as cuLinearRegression
from cuml.testing.datasets import (
    is_cuml_compatible_dataset,
    is_sklearn_compatible_dataset,
    make_regression,
    make_regression_dataset,
    regression_datasets,
    small_regression_dataset,
    split_datasets,
    standard_regression_datasets,
)
from cuml.testing.strategies import dataset_dtypes
from cuml.testing.utils import array_difference, array_equal


@given(
    datatype=dataset_dtypes(),
    algorithm=st.sampled_from(["eig", "svd", "cholesky", "lsmr"]),
    nrows=st.integers(min_value=1000, max_value=5000),
    column_info=st.sampled_from([[20, 10], [100, 50]]),
    ntargets=st.integers(min_value=1, max_value=2),
)
@example(
    datatype=np.float32,
    algorithm="eig",
    nrows=1000,
    column_info=[20, 10],
    ntargets=1,
)
@example(
    datatype=np.float64,
    algorithm="svd",
    nrows=5000,
    column_info=[100, 50],
    ntargets=2,
)
@example(
    datatype=np.float32,
    algorithm="cholesky",
    nrows=3000,
    column_info=[50, 20],
    ntargets=3,
)
@example(
    datatype=np.float32,
    algorithm="lsmr",
    nrows=3000,
    column_info=[50, 20],
    ntargets=3,
)
def test_linear_regression_model(
    datatype, algorithm, nrows, column_info, ntargets
):
    assume(ntargets == 1 or algorithm in ("cholesky", "svd", "lsmr"))

    ncols, n_info = column_info
    X_train, X_test, y_train, y_test = make_regression_dataset(
        datatype, nrows, ncols, n_info, n_targets=ntargets
    )

    # Initialization of cuML's linear regression model
    cuols = cuLinearRegression(fit_intercept=True, algorithm=algorithm)

    # fit and predict cuml linear regression model
    cuols.fit(X_train, y_train)
    cuols_predict = cuols.predict(X_test)

    # sklearn linear regression model initialization, fit and predict
    skols = skLinearRegression(fit_intercept=True)
    skols.fit(X_train, y_train)

    skols_predict = skols.predict(X_test)

    assert array_equal(skols_predict, cuols_predict, 1e-1, with_sign=True)


@given(
    ntargets=st.integers(min_value=1, max_value=2),
    datatype=dataset_dtypes(),
    algorithm=st.sampled_from(
        ["eig", "svd", "qr", "svd-qr", "cholesky", "lsmr"]
    ),
    fit_intercept=st.booleans(),
    distribution=st.sampled_from(["lognormal", "exponential", "uniform"]),
)
@example(
    ntargets=1,
    datatype=np.float32,
    algorithm="eig",
    fit_intercept=True,
    distribution="uniform",
)
@example(
    ntargets=2,
    datatype=np.float64,
    algorithm="svd",
    fit_intercept=False,
    distribution="lognormal",
)
@example(
    ntargets=2,
    datatype=np.float32,
    algorithm="cholesky",
    fit_intercept=True,
    distribution="exponential",
)
@example(
    ntargets=2,
    datatype=np.float32,
    algorithm="lsmr",
    fit_intercept=True,
    distribution="uniform",
)
def test_weighted_linear_regression(
    ntargets, datatype, algorithm, fit_intercept, distribution
):
    nrows, ncols, n_info = 1000, 20, 10
    max_weight = 10
    noise = 20

    assume(ntargets == 1 or algorithm in ("svd", "cholesky", "lsmr"))

    X_train, X_test, y_train, y_test = make_regression_dataset(
        datatype, nrows, ncols, n_info, noise=noise, n_targets=ntargets
    )

    # set weight per sample to be from 1 to max_weight
    if distribution == "uniform":
        wt = np.random.randint(1, high=max_weight, size=len(X_train))
        wt_test = np.random.randint(1, high=max_weight, size=len(X_test))
    elif distribution == "exponential":
        wt = np.random.exponential(size=len(X_train))
        wt_test = np.random.exponential(size=len(X_test))
    else:
        wt = np.random.lognormal(size=len(X_train))
        wt_test = np.random.lognormal(size=len(X_test))

    # Initialization of cuML's linear regression model
    cuols = cuLinearRegression(
        fit_intercept=fit_intercept, algorithm=algorithm
    )

    # fit and predict cuml linear regression model
    cuols.fit(X_train, y_train, sample_weight=wt)
    cuols_predict = cuols.predict(X_test)

    # sklearn linear regression model initialization, fit and predict
    skols = skLinearRegression(fit_intercept=fit_intercept)
    skols.fit(X_train, y_train, sample_weight=wt)

    skols_predict = skols.predict(X_test)

    assert array_equal(skols_predict, cuols_predict, 1e-1, with_sign=True)

    # Compare weighted scores
    sk_score = skols.score(X_test, y_test, sample_weight=wt_test)
    cu_score = cuols.score(X_test, y_test, sample_weight=wt_test)
    np.testing.assert_almost_equal(cu_score, sk_score)


@pytest.mark.parametrize("algorithm", ["cholesky", "lsmr", "svd", "eig"])
def test_linear_regression_short_wide(algorithm):
    X, y = make_regression(n_samples=80, n_features=200, random_state=42)

    sk_model = sklearn.linear_model.LinearRegression().fit(X, y)
    cu_model = cuml.LinearRegression(algorithm=algorithm).fit(X, y)
    sk_pred = sk_model.predict(X)
    cu_pred = cu_model.predict(X)
    atol = 1e-2 if algorithm == "lsmr" else 1e-6
    np.testing.assert_allclose(sk_pred, cu_pred, atol=atol)


@pytest.mark.parametrize(
    "kind",
    [
        "colinear",
        "square",
        "small-float64",
        "small-float32",
        "uniform",
        "normal",
    ],
)
def test_linear_regression_cholesky_edge_cases(kind):
    kws = {}
    tol = 1e-4
    if kind == "colinear":
        X, y = make_regression(n_samples=2000, n_features=100, random_state=42)
        X[:, ::20] = X[:, 0:1]
    elif kind == "square":
        X, y = make_regression(n_samples=50, n_features=50, random_state=42)
    elif kind == "small-float64":
        X, y = make_regression(n_samples=50, n_features=10, random_state=42)
        X *= np.sqrt(1e-13 / X.max())
    elif kind == "small-float32":
        # Almost zero, 1e-12 * eig.max() will underflow to 0
        X = np.diag([0, 1e-18]).astype("float32")
        y = np.zeros(2, dtype="float32")
        kws = {"fit_intercept": False}
    elif kind == "uniform":
        X = np.ones((3, 2), dtype="float32")
        y = np.array([1, 2, 3], dtype="float32")
    elif kind == "normal":
        rng = np.random.default_rng(0)
        X = rng.normal(size=(128, 128)).astype("float32")
        y = rng.normal(size=(128, 3)).astype("float32")
        tol = 1e-3

    sk_model = sklearn.linear_model.LinearRegression(**kws).fit(X, y)
    cu_model = cuml.LinearRegression(algorithm="cholesky", **kws).fit(X, y)

    sk_pred = sk_model.predict(X)
    cu_pred = cu_model.predict(X)
    np.testing.assert_allclose(sk_pred, cu_pred, atol=tol)

    if kind not in ("colinear", "normal"):
        # coefs may diverge a bit for these cases
        np.testing.assert_allclose(cu_model.coef_, sk_model.coef_, atol=tol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_linear_regression_rank_deficient(dtype, fit_intercept):
    """Rank-deficient X gives the minimum-norm solution, like sklearn.

    Roundoff can let a cholesky factorization of a singular gram matrix
    succeed, which must not silently return an arbitrary solution."""
    tol = 1e-3 if dtype == "float32" else 1e-8
    # Whether roundoff lets the factorization succeed varies per dataset,
    # so check several.
    for seed in range(10):
        rng = np.random.RandomState(seed)
        A = rng.rand(50, 4)
        X = np.column_stack([A, A[:, 0] + A[:, 1]]).astype(dtype)
        y = rng.rand(50).astype(dtype)

        cu_model = cuml.LinearRegression(fit_intercept=fit_intercept).fit(X, y)
        sk_model = sklearn.linear_model.LinearRegression(
            fit_intercept=fit_intercept
        ).fit(X, y)
        np.testing.assert_allclose(cu_model.coef_, sk_model.coef_, atol=tol)


def test_linear_regression_single_column():
    """Test that linear regression can be run on single column with more than
    46340 rows"""
    model = cuml.LinearRegression()
    model.fit(cp.random.rand(46341)[:, None], cp.random.rand(46341))


# The assumptions required to have this test pass are relatively strong.
# It should be possible to relax assumptions once #4963 is resolved.
# See also: test_linear_regression_model_default_generalized
@given(
    split_datasets(
        standard_regression_datasets(
            n_samples=st.just(1000),
            n_targets=st.integers(1, 10),
        ),
        test_sizes=st.just(0.2),
    )
)
@example(small_regression_dataset(np.float32))
@example(small_regression_dataset(np.float64))
def test_linear_regression_model_default(dataset):
    X_train, X_test, y_train, _ = dataset

    # Filter datasets based on required assumptions
    assume(is_sklearn_compatible_dataset(X_train, X_test, y_train))
    assume(is_cuml_compatible_dataset(X_train, X_test, y_train))

    # Initialization of cuML's linear regression model
    cuols = cuLinearRegression()

    # fit and predict cuml linear regression model
    cuols.fit(X_train, y_train)
    cuols_predict = cuols.predict(X_test)

    # sklearn linear regression model initialization and fit
    skols = skLinearRegression()
    skols.fit(X_train, y_train)

    skols_predict = skols.predict(X_test)

    target(float(array_difference(skols_predict, cuols_predict)))
    assert array_equal(skols_predict, cuols_predict, 1e-1, with_sign=True)


# TODO: Replace test_linear_regression_model_default with this test once #4963
# is resolved.
@pytest.mark.skip(reason="https://github.com/NVIDIA/cuml/issues/4963")
@given(split_datasets(regression_datasets()))
@example(small_regression_dataset(np.float32))
@example(small_regression_dataset(np.float64))
def test_linear_regression_model_default_generalized(dataset):
    X_train, X_test, y_train, _ = dataset

    # Filter datasets based on required assumptions
    assume(is_sklearn_compatible_dataset(X_train, X_test, y_train))
    assume(is_cuml_compatible_dataset(X_train, X_test, y_train))

    # Initialization of cuML's linear regression model
    cuols = cuLinearRegression()

    # fit and predict cuml linear regression model
    cuols.fit(X_train, y_train)
    cuols_predict = cuols.predict(X_test)

    # sklearn linear regression model initialization and fit
    skols = skLinearRegression()
    skols.fit(X_train, y_train)

    skols_predict = skols.predict(X_test)

    target(float(array_difference(skols_predict, cuols_predict)))
    assert array_equal(skols_predict, cuols_predict, 1e-1, with_sign=True)


@given(train_dtype=dataset_dtypes(), test_dtype=dataset_dtypes())
@example(train_dtype=np.float32, test_dtype=np.float32)
@example(train_dtype=np.float32, test_dtype=np.float64)
@example(train_dtype=np.float64, test_dtype=np.float32)
@example(train_dtype=np.float64, test_dtype=np.float64)
def test_linreg_predict_mixed_dtypes(train_dtype, test_dtype):
    X, y = make_regression(
        n_samples=50, n_features=10, n_informative=5, random_state=0
    )
    X = X.astype(train_dtype)
    y = y.astype(train_dtype)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.8, random_state=0
    )

    clf = cuLinearRegression()
    clf.fit(X_train, y_train)
    clf.predict(X_test.astype(test_dtype))


@pytest.mark.filterwarnings("ignore:Changing solver.*:UserWarning")
@given(
    algo=st.sampled_from(
        ["eig", "qr", "svd", "svd-jacobi", "svd-qr", "cholesky", "lsmr"]
    ),
    n_targets=st.integers(min_value=1, max_value=2),
    fit_intercept=st.booleans(),
    weighted=st.booleans(),
)
@example(algo="eig", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="qr", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="svd-qr", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="svd-jacobi", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="svd", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="svd", n_targets=2, fit_intercept=False, weighted=True)
@example(algo="cholesky", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="cholesky", n_targets=2, fit_intercept=False, weighted=True)
@example(algo="lsmr", n_targets=1, fit_intercept=True, weighted=False)
@example(algo="lsmr", n_targets=2, fit_intercept=False, weighted=False)
def test_linear_regression_input_mutation(
    algo, n_targets, fit_intercept, weighted
):
    """Check that `LinearRegression.fit`:
    - Never mutates y and sample_weight
    - Only sometimes mutates X
    """
    # Only "svd" and "lsmr" support n_targets > 1. While we do fallback
    # automatically (with a warning), there's no need to have hypothesis
    # explore those cases.
    assume(n_targets == 1 or algo in ("cholesky", "lsmr", "svd"))

    X, y = make_regression(n_targets=n_targets, random_state=42)
    if weighted:
        sample_weight = (
            cp.random.default_rng(42)
            .uniform(0.5, 1, y.shape[0])
            .astype("float32")
        )
        sample_weight_orig = sample_weight.copy()
    else:
        sample_weight = None

    # The solvers expected fortran-ordered inputs, and will always copy C
    # ordered inputs. Mutation can only happen for F-ordered inputs.
    X = cp.asarray(X, order="F", dtype="float32")
    y = cp.asarray(y, order="F", dtype="float32")
    X_orig = X.copy()
    y_orig = y.copy()

    params = {"algorithm": algo, "fit_intercept": fit_intercept}

    # Default never mutates inputs
    cuml.LinearRegression(**params).fit(X, y, sample_weight=sample_weight)
    cp.testing.assert_allclose(X, X_orig)
    cp.testing.assert_allclose(y, y_orig)
    if weighted:
        cp.testing.assert_allclose(sample_weight, sample_weight_orig)

    cuml.LinearRegression(copy_X=False, **params).fit(
        X, y, sample_weight=sample_weight
    )
    # y and sample_weight are never mutated
    cp.testing.assert_allclose(y, y_orig)
    if weighted:
        cp.testing.assert_allclose(sample_weight, sample_weight_orig)
    # The interface doesn't actually care if X is mutated if copy_X=False,
    # but if our solvers stop mutating (and we can avoid a copy) it'd be good
    # to notice. Asserting the current behavior here for now.
    if n_targets == 1 and algo in ["eig", "qr", "svd-jacobi", "svd-qr"]:
        # `eig` sometimes mutates and sometimes doesn't, the others always do
        if algo != "eig":
            assert not cp.array_equal(X, X_orig)
    elif algo in ("cholesky", "svd", "lsmr") and (fit_intercept or weighted):
        # The cupy solvers also mutates in this case
        assert not cp.array_equal(X, X_orig)
    else:
        # All other options don't mutate
        cp.testing.assert_array_equal(X, X_orig)


@pytest.mark.parametrize("n_features", [1, 3])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_linear_regression_cudf_input_mutation(n_features, fit_intercept):
    """Selecting one column of a cudf DataFrame gives a view of its data, so
    `fit` must copy it before centering or rescaling."""
    rng = np.random.default_rng(42)
    features = [f"x{i}" for i in range(n_features)]
    df = cudf.DataFrame(
        {
            name: rng.uniform(1, 2, size=50)
            for name in [*features, "y", "weight"]
        }
    )
    df_orig = df.copy(deep=True)

    cuml.LinearRegression(fit_intercept=fit_intercept).fit(
        df[features], df[["y"]], sample_weight=df["weight"]
    )
    cudf.testing.assert_frame_equal(df, df_orig)


def test_linear_regression_single_categorical_column():
    X = cudf.DataFrame({"x": np.arange(40) % 7})
    y = cp.arange(40.0)
    expected = cuml.LinearRegression().fit(X, y)
    res = cuml.LinearRegression().fit(X.astype("category"), y)
    cp.testing.assert_allclose(
        cp.asarray(res.coef_), cp.asarray(expected.coef_), rtol=1e-4
    )


@pytest.mark.parametrize(
    "algorithm, fit_intercept",
    [("lsmr", True), ("lsmr", False), ("cholesky", False)],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("n_targets", [0, 1, 3])
@pytest.mark.parametrize("format", ["coo", "csr", "csc"])
def test_linear_regression_sparse(
    algorithm, fit_intercept, dtype, weighted, n_targets, format
):
    n_samples, n_features = 3000, 500
    rng = np.random.default_rng(42)
    coef = rng.random((n_features, n_targets) if n_targets else n_features)
    if fit_intercept:
        intercept = rng.uniform(-10, 10, size=n_targets or ())
    else:
        intercept = 0.0
    X = scipy.sparse.rand(
        n_samples,
        n_features,
        density=0.2,
        random_state=42,
        dtype=dtype,
        format=format,
    )
    y = (X.dot(coef) + intercept).astype(dtype)

    if weighted:
        sample_weight = rng.uniform(0.5, 1, size=n_samples).astype(dtype)
    else:
        sample_weight = None

    cu_model = cuml.LinearRegression(
        algorithm=algorithm, fit_intercept=fit_intercept
    )
    cu_model.fit(X, y, sample_weight=sample_weight)
    cu_pred = cu_model.predict(X)

    sk_model = sklearn.linear_model.LinearRegression(
        fit_intercept=fit_intercept
    )
    sk_model.fit(X, y, sample_weight=sample_weight)
    sk_pred = sk_model.predict(X).reshape(cu_pred.shape)

    # Check shapes and dtypes
    assert cu_model.coef_.dtype == dtype
    assert cu_model.coef_.shape == (
        (n_targets, n_features) if n_targets >= 1 else (n_features,)
    )
    if fit_intercept:
        assert cu_model.intercept_.dtype == dtype
        assert cu_model.intercept_.shape == (
            (n_targets,) if n_targets > 0 else ()
        )
    else:
        assert cu_model.intercept_ == 0.0
    assert cu_pred.shape == (
        (n_samples, n_targets) if n_targets >= 1 else (n_samples,)
    )

    # Check predictions are close
    np.testing.assert_allclose(cu_pred, sk_pred, atol=1e-2)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("n_targets", [0, 3])
@pytest.mark.parametrize("algorithm", ["auto", "nnls"])
@pytest.mark.parametrize("X_order", ["C", "F"])
@pytest.mark.parametrize("y_order", ["C", "F"])
def test_linear_regression_positive(
    dtype, fit_intercept, weighted, n_targets, algorithm, X_order, y_order
):
    n_samples, n_features = 400, 20
    rng = np.random.default_rng(0)
    # Mixed-sign ground truth, so the non-negativity constraint is active
    coef_shape = (n_features, n_targets) if n_targets else (n_features,)
    coef = rng.normal(size=coef_shape)
    X = rng.normal(size=(n_samples, n_features)).astype(dtype, order=X_order)
    noise = 0.1 * rng.normal(size=(n_samples,) + coef.shape[1:])
    y = (X @ coef + 2.0 + noise).astype(dtype, order=y_order)
    sample_weight = (
        rng.uniform(0.5, 1, size=n_samples).astype(dtype) if weighted else None
    )

    cu_model = cuml.LinearRegression(
        fit_intercept=fit_intercept, positive=True, algorithm=algorithm
    ).fit(X, y, sample_weight=sample_weight)
    sk_model = sklearn.linear_model.LinearRegression(
        fit_intercept=fit_intercept, positive=True
    ).fit(X, y, sample_weight=sample_weight)

    cu_coef = cp.asnumpy(cu_model.coef_)
    assert cu_model.coef_.dtype == dtype
    assert cu_coef.shape == sk_model.coef_.shape
    assert (cu_coef >= 0).all()
    assert (cu_coef == 0).any()  # the constraint is actually active
    np.testing.assert_allclose(cu_coef, sk_model.coef_, atol=1e-3)
    np.testing.assert_allclose(
        cp.asnumpy(cu_model.intercept_), sk_model.intercept_, atol=1e-3
    )
    np.testing.assert_allclose(
        cp.asnumpy(cu_model.predict(X)).reshape(-1),
        sk_model.predict(X).reshape(-1),
        atol=1e-2,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("multi_output", [True, False])
@pytest.mark.parametrize("uniform_weights", [True, False])
@pytest.mark.parametrize("scale", [1e-12, 1e-8, 1e8])
def test_linear_regression_positive_sample_weight_scale(
    dtype, fit_intercept, multi_output, uniform_weights, scale
):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 4)).astype(dtype)
    coef = np.array([1.0, -2.0, 3.0, -0.5], dtype=dtype)
    y = X @ coef + dtype(2.0)
    if multi_output:
        y = np.column_stack((y, -y))
    weights = np.ones(40, dtype=dtype)
    if not uniform_weights:
        weights = rng.uniform(0.5, 2.0, size=40).astype(dtype)
        weights[::5] = 0.0

    reference = sklearn.linear_model.LinearRegression(
        positive=True, fit_intercept=fit_intercept
    ).fit(X, y, sample_weight=weights)
    baseline = cuml.LinearRegression(
        positive=True, fit_intercept=fit_intercept
    ).fit(X, y, sample_weight=weights)

    scaled_weights = cp.asarray(weights * dtype(scale))
    original_weights = scaled_weights.copy()
    model = cuml.LinearRegression(
        positive=True, fit_intercept=fit_intercept
    ).fit(X, y, sample_weight=scaled_weights)

    np.testing.assert_array_equal(
        cp.asnumpy(scaled_weights), cp.asnumpy(original_weights)
    )
    assert model.coef_.dtype == dtype
    for expected in (baseline, reference):
        np.testing.assert_allclose(
            cp.asnumpy(model.coef_), cp.asnumpy(expected.coef_), atol=1e-5
        )
        np.testing.assert_allclose(
            cp.asnumpy(model.intercept_),
            cp.asnumpy(expected.intercept_),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            cp.asnumpy(model.predict(X)),
            cp.asnumpy(expected.predict(X)),
            atol=1e-4,
        )


@pytest.mark.parametrize(
    "algorithm", ["eig", "svd", "lsmr", "qr", "svd-qr", "svd-jacobi"]
)
def test_linear_regression_positive_incompatible_algorithm(algorithm):
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = X.sum(axis=1)
    model = cuml.LinearRegression(positive=True, algorithm=algorithm)
    with pytest.raises(ValueError, match="positive=True"):
        model.fit(X, y)


def test_linear_regression_nnls_requires_positive():
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = X.sum(axis=1)
    model = cuml.LinearRegression(positive=False, algorithm="nnls")
    with pytest.raises(ValueError, match="requires `positive=True`"):
        model.fit(X, y)


@pytest.mark.parametrize("algorithm", ["auto", "nnls"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_linear_regression_positive_rejects_sparse(algorithm, fmt):
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = X.sum(axis=1)
    model = cuml.LinearRegression(positive=True, algorithm=algorithm)
    with pytest.raises(TypeError, match=r"\.toarray\(\)"):
        model.fit(scipy.sparse.coo_matrix(X).asformat(fmt), y)


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_linear_regression_positive_single_sample(fit_intercept):
    X = np.array([[1.0]])
    y = np.array([2.0])
    cu_model = cuml.LinearRegression(
        positive=True, fit_intercept=fit_intercept
    ).fit(X, y)
    sk_model = sklearn.linear_model.LinearRegression(
        positive=True, fit_intercept=fit_intercept
    ).fit(X, y)
    np.testing.assert_allclose(
        cp.asnumpy(cu_model.coef_), sk_model.coef_, atol=1e-5
    )
    np.testing.assert_allclose(
        cp.asnumpy(cu_model.intercept_), sk_model.intercept_, atol=1e-5
    )


@pytest.mark.parametrize("X_shape", [(10, 5), (10, 20), (100, 100)])
@pytest.mark.parametrize("fit_intercept", [False, True])
def test_linear_regression_sample_weight_consistency(X_shape, fit_intercept):
    rng = np.random.RandomState(42)
    n_samples, n_features = X_shape

    X = rng.rand(n_samples, n_features)
    y = rng.rand(n_samples)
    params = dict(fit_intercept=fit_intercept)

    reg = cuml.LinearRegression(**params).fit(X, y, sample_weight=None)
    coef = reg.coef_.copy()
    if fit_intercept:
        intercept = reg.intercept_

    # 1) sample_weight=np.ones(..) must be equivalent to sample_weight=None,
    # a special case of check_sample_weight_equivalence(name, reg), but we also
    # test with sparse input.
    sample_weight = np.ones_like(y)
    reg.fit(X, y, sample_weight=sample_weight)
    np.testing.assert_allclose(reg.coef_, coef, rtol=1e-6)
    if fit_intercept:
        np.testing.assert_allclose(reg.intercept_, intercept)

    # 2) sample_weight=None should be equivalent to sample_weight = number
    sample_weight = 123.0
    reg.fit(X, y, sample_weight=sample_weight)
    np.testing.assert_allclose(reg.coef_, coef, rtol=1e-6)
    if fit_intercept:
        np.testing.assert_allclose(reg.intercept_, intercept)

    # 3) scaling of sample_weight should have no effect, cf. np.average()
    sample_weight = rng.uniform(low=0.01, high=2, size=X.shape[0])
    reg = reg.fit(X, y, sample_weight=sample_weight)
    coef = reg.coef_.copy()
    if fit_intercept:
        intercept = reg.intercept_

    reg.fit(X, y, sample_weight=np.pi * sample_weight)
    np.testing.assert_allclose(reg.coef_, coef, rtol=1e-6)
    if fit_intercept:
        np.testing.assert_allclose(reg.intercept_, intercept)

    # 4) setting elements of sample_weight to 0 is equivalent to removing these samples
    sample_weight_0 = sample_weight.copy()
    sample_weight_0[-5:] = 0
    y[-5:] *= 1000  # to make excluding those samples important
    reg.fit(X, y, sample_weight=sample_weight_0)
    coef_0 = reg.coef_.copy()
    if fit_intercept:
        intercept_0 = reg.intercept_
    reg.fit(X[:-5], y[:-5], sample_weight=sample_weight[:-5])
    np.testing.assert_allclose(reg.coef_, coef_0, rtol=1e-5)
    if fit_intercept:
        np.testing.assert_allclose(reg.intercept_, intercept_0)

    # 5) check that multiplying sample_weight by 2 is equivalent to repeating
    # corresponding samples twice
    X2 = np.concatenate([X, X[: n_samples // 2]], axis=0)
    y2 = np.concatenate([y, y[: n_samples // 2]])
    sample_weight_1 = sample_weight.copy()
    sample_weight_1[: n_samples // 2] *= 2
    sample_weight_2 = np.concatenate(
        [sample_weight, sample_weight[: n_samples // 2]], axis=0
    )

    reg1 = cuml.LinearRegression(**params).fit(
        X, y, sample_weight=sample_weight_1
    )
    reg2 = cuml.LinearRegression(**params).fit(
        X2, y2, sample_weight=sample_weight_2
    )
    np.testing.assert_allclose(reg1.coef_, reg2.coef_, rtol=1e-6)
    if fit_intercept:
        np.testing.assert_allclose(reg1.intercept_, reg2.intercept_)
