#
# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import math

from cuml.internals import get_handle
from cuml.internals.validation import check_array
from cuml.metrics.cluster.utils import LABEL_DTYPES, encode_labels

from libc.stdint cimport uintptr_t
from pylibraft.common.handle cimport handle_t


cdef extern from "cuml/metrics/metrics.hpp" namespace "ML::Metrics" nogil:
    double entropy(const handle_t &handle,
                   const int *y,
                   const int n,
                   const int lower_class_range,
                   const int upper_class_range) except +


def cython_entropy(clustering, base=None) -> float:
    """
    Computes the entropy of a distribution for given probability values.

    Parameters
    ----------
    clustering : array-like (device or host) shape = (n_samples,)
        Clustering of labels. Probabilities are computed based on occurrences
        of labels. For instance, to represent a fair coin (2 equally possible
        outcomes), the clustering could be [0,1]. For a biased coin with 2/3
        probability for tail, the clustering could be [0, 0, 1].
    base: float, optional
        The logarithmic base to use, defaults to e (natural logarithm).

    Returns
    -------
    S : float
        The calculated entropy.
    """
    handle = get_handle()
    cdef handle_t *handle_ = <handle_t*> <size_t> handle.getHandle()

    clustering = check_array(
        clustering,
        ensure_2d=False,
        order='C',
        dtype=LABEL_DTYPES,
        input_name='clustering',
    )
    if clustering.ndim == 2 and clustering.shape[1] != 1:
        raise ValueError(
            "clustering must have shape (n_samples,) or (n_samples, 1), got "
            f"{clustering.shape}"
        )
    clustering, n_classes = encode_labels(clustering.ravel())
    cdef int n_rows = clustering.shape[0]
    lower_class_range = 0
    upper_class_range = n_classes - 1

    cdef uintptr_t clustering_ptr = clustering.data.ptr

    S = entropy(handle_[0],
                <int*> clustering_ptr,
                n_rows,
                <int> lower_class_range,
                <int> upper_class_range)

    if base is not None:
        # S needs to be converted from base e
        S = math.log(math.exp(S), base)

    return S
