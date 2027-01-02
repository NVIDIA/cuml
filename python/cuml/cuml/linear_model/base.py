# SPDX-FileCopyrightText: Copyright (c) 2020-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cudf
import cupy as cp
import cupyx.scipy.sparse as cp_sp
import cupyx.scipy.sparse.linalg
import numpy as np
from cupyx.scipy.linalg import solve_triangular

from cuml.common.doc_utils import generate_docstring
from cuml.common.sparse import sparse_gram
from cuml.internals.outputs import mlfunc
from cuml.internals.validation import check_inputs, check_is_fitted
from cuml.solvers.nnls import _nnls


class LinearPredictMixin:
    @generate_docstring(
        return_values={
            "name": "preds",
            "type": "dense",
            "description": "Predicted values",
            "shape": "(n_samples, 1)",
        }
    )
    @mlfunc(preserve_index=True)
    def predict(self, X):
        """
        Predicts `y` values for `X`.
        """
        check_is_fitted(self)

        X = check_inputs(
            self,
            X,
            dtype=self.coef_.dtype,
            order=None,
            accept_sparse=True,
        )

        out = X @ self.coef_.T
        out += self.intercept_
        return out


class LinearClassifierMixin:
    @generate_docstring(
        X="dense_sparse",
        return_values={
            "name": "scores",
            "type": "dense",
            "description": "Confidence scores",
            "shape": "(n_samples,) or (n_samples, n_classes)",
        },
    )
    @mlfunc(preserve_index=True)
    def decision_function(self, X):
        """Predict confidence scores for samples."""
        check_is_fitted(self)

        X = check_inputs(
            self,
            X,
            dtype=self.coef_.dtype,
            order=None,
            accept_sparse=True,
        )

        out = X @ self.coef_.T
        out += self.intercept_

        if out.ndim > 1 and out.shape[1] == 1:
            out = out.reshape(-1)

        return out


def center_and_scale(
    X,
    y,
    sample_weight=None,
    fit_intercept=True,
    may_mutate_X=False,
    may_mutate_y=False,
):
    """Common preprocessing for X and y for fitting a linear model.

    Performs centering and scaling of X and y.

    Parameters
    ----------
    X : dense or sparse array, shape (n_samples, n_features)
        The features.
    y : dense array, shape (n_samples,) or (n_samples, n_targets)
        The targets.
    sample_weight : cp.ndarray or None
        The sample weights.
    fit_intercept : bool
        Whether to fit an intercept.
    may_mutate_X : bool
        Whether to allow mutating X inplace to save memory when possible.
    may_mutate_y : bool
        Whether to allow mutating y inplace to save memory when possible.

    Returns
    -------
    X : cupy.ndarray or cupyx.scipy.sparse.sp_matrix, shape (n_samples, n_features)
        Rescaled by sample weights. Also centered if dense.
    y : cupy.ndarray, shape (n_samples, 1) or (n_samples, n_targets)
        Rescaled by sample weights and centered.
    X_offset : cupy.ndarray or None, shape (n_features,)
        The per-column mean of X, or None if ``fit_intercept=False``.
    y_offset : cupy.ndarray or None, shape (n_targets,)
        The per-column mean of y, or None if ``fit_intercept=False``.
    sample_weight_sqrt : cupy.ndarray or None, shape (n_samples,)
        The sqrt of the ``sample_weight``, or None if unweighted.
    """
    X_is_sparse = cp_sp.issparse(X)

    # Ensure 2D
    if X.ndim == 1:
        X = X[:, None]
    if y.ndim == 1:
        y = y[:, None]

    if fit_intercept:
        if sample_weight is not None:
            # Offset by weighted mean
            den = sample_weight.sum()
            if X_is_sparse:
                X_offset = (
                    X.multiply(sample_weight[:, None]).sum(axis=0).ravel()
                    / den
                )
            else:
                X_offset = (X * sample_weight[:, None]).sum(axis=0) / den
            y_offset = (y * sample_weight[:, None]).sum(axis=0) / den
        else:
            # Offset by mean
            X_offset = X.mean(axis=0).ravel()
            y_offset = y.mean(axis=0)

        # Subtract offset, reusing existing buffers when possible
        if not X_is_sparse:
            # Don't offset sparse X since that would remove sparsity.
            # Instead that's handled later in the solvers.
            X = cp.subtract(
                X,
                X_offset,
                out=X if may_mutate_X else None,
            )
            may_mutate_X = True
        y = cp.subtract(y, y_offset, out=y if may_mutate_y else None)
        may_mutate_y = True
    else:
        X_offset = y_offset = None

    if sample_weight is not None:
        sqrt_weight = cp.sqrt(sample_weight)
        # Multiply by sqrt(weight), reusing existing buffers when possible
        if X_is_sparse:
            X = X.multiply(sqrt_weight[:, None])
        else:
            X = cp.multiply(
                X,
                sqrt_weight[:, None],
                out=X if may_mutate_X else None,
            )
        y = cp.multiply(
            y, sqrt_weight[:, None], out=y if may_mutate_y else None
        )
    else:
        sqrt_weight = None

    return X, y, X_offset, y_offset, sqrt_weight


def cuda_ptr(X):
    """Returns a pointer to a backing device array, or None if not a device array"""
    if isinstance(X, cudf.DataFrame) and X.shape[1] == 1:
        # A single column converts to cupy without a copy, but a DataFrame has
        # no array interface. Look at the column instead. Don't use `iloc`, it
        # copies the column when cudf spilling is enabled.
        _, X = next(iter(X.items()))
    try:
        interface = getattr(X, "__cuda_array_interface__", None)
    except TypeError:
        # Raised by cudf for categorical data, which is always copied
        return None
    return None if interface is None else interface["data"][0]


_ridge_transform = cp.ElementwiseKernel(
    "T x, T s, T alpha, T thresh",
    "T out",
    "out = s < thresh ? 0 : x * s / (s * s + alpha)",
    "_ridge_transform",
)
_ridge_transform_no_alpha = cp.ElementwiseKernel(
    "T x, T s, T thresh",
    "T out",
    "out = s < thresh ? 0 : x / s",
    "_ridge_transform_no_alpha",
)


def _fit_cholesky(X, y, alpha):
    """Fits a least-squares problem using a cholesky decomposition."""
    X_is_sparse = cp_sp.issparse(X)

    n_samples, n_features = X.shape
    n_targets = y.shape[1]

    if dual := n_samples < n_features:
        N = n_samples
        A = sparse_gram(X, transpose=True) if X_is_sparse else X.dot(X.T)
        B = y
    else:
        N = n_features
        A = sparse_gram(X) if X_is_sparse else X.T.dot(X)
        B = X.T.dot(y)

    # Roundoff can let a singular `A` factor with a tiny pivot, giving an
    # arbitrary solution instead of the minimum-norm one. Treat a pivot this
    # small relative to its diagonal entry as a failed factorization. Exactly
    # singular systems measure at <1 * N * eps.
    tol = 10 * N * np.finfo(X.dtype).eps

    def _solve(A, B):
        """Returns the `w` solution of `A @ w = B`"""
        with cupyx.errstate(linalg="raise"):
            L = cp.linalg.cholesky(A)
        if (cp.diag(L) ** 2 < tol * cp.diag(A)).any():
            raise cp.linalg.LinAlgError
        coef = solve_triangular(
            L.T, solve_triangular(L, B, lower=True), lower=False
        )
        if cp.isnan(coef).any():
            raise cp.linalg.LinAlgError
        return coef

    if (alpha == alpha[0]).all():
        # uniform alpha, only one _solve needed
        if alpha[0] != 0.0:
            A.flat[:: N + 1] += alpha[0]
        coefs = _solve(A, B).T
    else:
        coefs = cp.empty((n_targets, N), dtype=X.dtype)
        A_diag = cp.diag(A)
        for i in range(n_targets):
            A.flat[:: N + 1] = A_diag + alpha[i]
            coefs[i, :] = _solve(A, B[:, i, None]).ravel()

    if dual:
        coefs = X.T.dot(coefs.T).T

    return coefs


def fit_least_squares(
    X,
    y,
    sample_weight=None,
    *,
    fit_intercept=True,
    alpha=0.0,
    solver="svd",
    tol=1e-6,
    rthresh=None,
    max_iter=None,
    may_mutate_X=False,
    may_mutate_y=False,
):
    """Fit a (possibly regularized) least-squares problem.

    Parameters
    ----------
    X : cp.ndarray or cupyx.scipy.sparse.sp_matrix, shape (n_samples, n_features)
        The features.
    y : cp.ndarray array, shape (n_samples,) or (n_samples, n_targets)
        The targets.
    sample_weight : cp.ndarray or None
        The sample weights.
    fit_intercept : bool
        Whether to fit an intercept.
    alpha : float or cp.ndarray
        Ridge regularization strength. Must be a non-negative float. Defaults
        to 0 for no regularization (a LinearRegression).
    solver : {'svd', 'cholesky', 'lsmr', 'nnls'}
        The solver to use.
    tol : float
        Tolerance, used by the LSMR and NNLS solvers.
    rthresh : float or None, default=None
        The relative threshold to use in the SVD solver. If `None`, a fixed
        threshold is used.
    max_iter : int or None
        Maximum number of iterations, used by the LSMR solver.
    may_mutate_X : bool
        Whether to allow mutating X inplace to save memory when possible.
    may_mutate_y : bool
        Whether to allow mutating y inplace to save memory when possible.

    Returns
    -------
    coef : cp.ndarray, shape (n_features,) or (n_targets, n_features)
        The fitted coefficients. Returns a 1D array if y is 1D, 2D otherwise.
    intercept : float or cp.ndarray, shape (n_targets,)
        The intercept. A scalar if y is 1D, otherwise an array.
    n_iter : np.ndarray or None
        The number of solver iterations ran per-target if using the LSMR
        solver, None otherwise.
    solver : str
        The actual solver used. May be different from input `solver` if
        `solver='cholesky'` and a fallback was required.
    """
    if solver not in ("cholesky", "svd", "lsmr", "nnls"):
        raise ValueError(f"Unsupported solver={solver!r}")

    if X_is_sparse := cp_sp.issparse(X):
        if solver not in ("cholesky", "lsmr"):
            raise ValueError(f"{solver=!r} doesn't support sparse inputs")
        if fit_intercept and solver == "cholesky":
            raise ValueError(
                "{solver=!r} with sparse X and {fit_intercept=} is not supported"
            )
        # Centering and lsmr are much faster with CSR/CSC inputs
        if X.format not in ("csr", "csc"):
            X = X.tocsr()

    if solver == "nnls" and sample_weight is not None:
        # Keep the absolute NNLS tolerance independent of the weight scale.
        sample_weight = sample_weight / sample_weight.mean()

    y_1d = y.ndim == 1
    X, y, X_offset, y_offset, sqrt_weight = center_and_scale(
        X,
        y,
        sample_weight=sample_weight,
        fit_intercept=fit_intercept,
        may_mutate_X=may_mutate_X,
        may_mutate_y=may_mutate_y,
    )

    # Normalize alpha to a cupy array of shape (n_targets,)
    if cp.isscalar(alpha):
        alpha = cp.full(y.shape[1], alpha, dtype=X.dtype)

    if solver == "cholesky":
        try:
            coef = _fit_cholesky(X, y, alpha)
            n_iter = None
        except cp.linalg.LinAlgError:
            # cholesky failed, fallback to a different solver
            solver = "lsmr" if X_is_sparse else "svd"

    if solver == "svd":
        u, s, vh = cp.linalg.svd(X, full_matrices=False)
        if rthresh is None:
            thresh = X.dtype.type(1e-15)
        else:
            thresh = X.dtype.type(s.max().item() * rthresh)
            if thresh <= 0:
                thresh = X.dtype.type(1e-15)
        if alpha is None or (alpha == 0).all():
            # Small optimization in the case of all-zero alpha
            temp = _ridge_transform_no_alpha(u.T.dot(y), s[:, None], thresh)
        else:
            temp = _ridge_transform(u.T.dot(y), s[:, None], alpha, thresh)
        coef = vh.T.dot(temp).T
        n_iter = None
    elif solver == "lsmr":
        if X_is_sparse and fit_intercept:
            # To keep sparsity, sparse inputs aren't already centered when
            # fitting an intercept. We handle removing the offset within the
            # fit via a LinearOperator.
            if sqrt_weight is None:
                A = cp_sp.linalg.LinearOperator(
                    shape=X.shape,
                    matvec=lambda w: X.dot(w) - w.dot(X_offset),
                    rmatvec=lambda w: X.T.dot(w) - X_offset * w.sum(),
                )
            else:
                A = cp_sp.linalg.LinearOperator(
                    shape=X.shape,
                    matvec=lambda w: X.dot(w) - sqrt_weight * w.dot(X_offset),
                    rmatvec=lambda w: X.T.dot(w)
                    - X_offset * w.dot(sqrt_weight),
                )
        else:
            A = X

        coef = cp.empty((y.shape[1], X.shape[1]), dtype=X.dtype)
        n_iter = np.empty(y.shape[1], dtype=np.int32)
        damp = cp.sqrt(alpha)

        for i in range(y.shape[1]):
            b = y[:, i]
            info = cp_sp.linalg.lsmr(
                A,
                b,
                damp=damp[i],
                atol=tol,
                btol=tol,
                maxiter=max_iter,
            )
            coef[i] = info[0]
            n_iter[i] = info[2]
    elif solver == "nnls":
        # Non-negative least squares: one problem per target, shared X.
        X = cp.asfortranarray(X)
        y = cp.asfortranarray(y)
        coef, _ = _nnls(X, y, compute_rnorm=False, tol=tol)
        coef = coef.T
        n_iter = None

    if fit_intercept:
        intercept = y_offset - cp.dot(X_offset, coef.T)
        if y_1d:
            intercept = coef.dtype.type(intercept.item())
    else:
        intercept = 0.0
    if y_1d:
        coef = coef.ravel()

    return coef, intercept, n_iter, solver
