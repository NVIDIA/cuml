#
# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import cupy as cp
import numpy as np
import pandas as pd

from cuml.internals.validation import check_array, check_consistent_length

# Label dtypes that are kept as they are. check_array converts other inputs,
# such as object arrays, to the first one. float64 holds float labels exactly,
# and integer labels exactly up to 2**53.
LABEL_DTYPES = (
    np.float64,
    np.float32,
    np.float16,
    np.int64,
    np.int32,
    np.int16,
    np.int8,
    np.uint64,
    np.uint32,
    np.uint16,
    np.uint8,
    np.bool_,
)


def check_labels(labels, **kwargs):
    """Validate labels with ``check_array``, keeping any dtype in LABEL_DTYPES.

    Lists and tuples go through ``cp.asarray`` first, so that integer labels
    become int64 rather than float64 and stay exact beyond 2**53.
    """
    if isinstance(labels, (list, tuple)):
        try:
            labels = cp.asarray(labels)
        except ValueError:
            # CuPy can't hold the inferred dtype, e.g. for numeric strings.
            # Leave the conversion to float64 to check_array.
            pass
    # Materialize object Series on host to avoid cudf.pandas returning
    # an array proxy whose host-to-device transfer is blocked.
    if isinstance(labels, pd.Series) and labels.dtype == np.dtype("object"):
        labels = np.asarray(labels)
    return check_array(
        labels, ensure_2d=False, order="C", dtype=LABEL_DTYPES, **kwargs
    )


def encode_labels(labels):
    """Map labels to int32 indices into their sorted unique values.

    Encode before narrowing to int32, so that distinct labels stay distinct.
    Casting first would wrap int64 labels outside the int32 range and truncate
    float labels, merging some of them.

    Returns ``(encoded, n_classes)``.
    """
    classes, encoded = cp.unique(labels, return_inverse=True)
    encoded = encoded.astype("int32", copy=False)
    # libcuml reads the encoded labels on its own stream, so wait for CuPy.
    cp.cuda.get_current_stream().synchronize()
    return encoded, classes.shape[0]


def prepare_cluster_metric_inputs(labels_true, labels_pred):
    """Validate and encode the labels for the clustering comparison metrics.

    Returns ``(y_true, y_pred, n_rows, lower_class_range, upper_class_range)``
    where ``y_true`` and ``y_pred`` are C-contiguous int32 ``cupy.ndarray``
    arrays whose label values have been remapped to the contiguous ranges
    ``[0, n_classes - 1]`` and ``[0, n_clusters - 1]``, and
    ``[lower_class_range, upper_class_range]`` covers both.
    """
    y_true = check_labels(
        labels_true, ensure_min_samples=0, input_name="labels_true"
    )
    y_pred = check_labels(
        labels_pred, ensure_min_samples=0, input_name="labels_pred"
    )
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "labels_true and labels_pred must be 1D arrays, got shapes "
            f"{y_true.shape} and {y_pred.shape}"
        )
    check_consistent_length(y_true, y_pred)
    n_rows = y_true.shape[0]

    # Encode each labeling on its own. Promoting both to a common dtype could
    # also merge distinct labels, e.g. large int64 labels compared as float64.
    y_true, n_classes = encode_labels(y_true)
    y_pred, n_clusters = encode_labels(y_pred)

    lower_class_range = 0
    upper_class_range = max(n_classes, n_clusters) - 1

    return y_true, y_pred, n_rows, lower_class_range, upper_class_range
