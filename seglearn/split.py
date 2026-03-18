"""
This module has two classes for splitting time series data temporally - where train/test or fold
splits are created within each of the time series' in the time series data. This splitting approach
is for evaluating how well the algorithm performs on segments drawn from the same time series but
excluded from the training set. The performance from this splitting approach should be similar to
performance on the training data so long as the data in each series is relatively uniform.

Note that splitting along the temporal axis violates the assumption of independence between train
and test samples, as successive samples in a sequence or series are not iid. However, temporal
splitting is still useful in certain cases such as for the analysis of a single sequence / series.
"""

# Author: David Burns
# License: BSD

import numpy as np
from sklearn.model_selection._split import _build_repr

from .util import check_ts_data, get_ts_data_parts
from .base import TS_Data


class TemporalKFold(object):
    """
    K-fold iterator variant for temporal splitting of time series data

    The time series' are divided in time with no overlap, and are balanced.

    By splitting the time series', the number of samples in the data set is changed and so new
    arrays for the data and target are returned by the ``split`` function in addition to the
    iterator.

    Parameters
    ----------
    n_splits : int > 1
        number of folds

    Examples
    --------
    >>> from seglearn.split import TemporalKFold
    >>> from seglearn.datasets import load_watch
    >>> data = load_watch()
    >>> splitter = TemporalKFold(n_splits=4)
    >>> X, y, cv = splitter.split(data['X'], data['y'])

    """

    def __init__(self, n_splits=3):
        """TODO: Implement this function"""
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits

    def __repr__(self):
        """TODO: Implement this function"""
        return _build_repr(self)

    def split(self, X, y):
        """
        Splits time series data and target arrays, and generates splitting indices

        Parameters
        ----------
        X : array-like, shape [n_series, ...]
           Time series data and (optionally) contextual data
        y : array-like shape [n_series, ]
            target vector

        Returns
        -------
        X : array-like, shape [n_series * n_splits, ]
            Split time series data and contextual data
        y : array-like, shape [n_series * n_splits]
            Split target data
        cv : list, shape [2, n_splits]
            Splitting indices
        """
        """TODO: Implement this function"""
        check_ts_data(X, y)
        Xt, Xc = get_ts_data_parts(X)
        
        # Split each time series into temporal folds
        Xs, ys = self._ts_slice(Xt, y)
        
        # Create cross-validation indices
        cv = self._make_indices(len(y))
        
        # Combine time series data with contextual data
        if Xc is not None:
            Xc_rep = []
            for xc in Xc:
                Xc_rep.extend([xc] * self.n_splits)
            X = TS_Data(Xs, Xc_rep)
        else:
            X = Xs
        
        y = ys
        
        return X, y, cv

    def _ts_slice(self, Xt, y):
        """ takes time series data, and splits each series into temporal folds """
        n_splits = self.n_splits
        Xs = []
        ys = []
        
        # Check if y is a time series or contextual
        # y is time series if len(np.atleast_1d(y[0])) == len(Xt[0])
        if len(np.atleast_1d(y[0])) == len(Xt[0]):
            # y is a time series - split it
            for i in range(len(Xt)):
                series = Xt[i]
                target = y[i]
                n_samples = len(series)
                
                fold_size = n_samples // n_splits
                remainder = n_samples % n_splits
                
                start = 0
                for fold in range(n_splits):
                    end = start + fold_size + (1 if fold < remainder else 0)
                    Xs.append(series[start:end])
                    ys.append(target[start:end])
                    start = end
        else:
            # y is contextual - don't split, repeat for each fold
            for i in range(len(Xt)):
                series = Xt[i]
                n_samples = len(series)
                
                fold_size = n_samples // n_splits
                remainder = n_samples % n_splits
                
                start = 0
                for fold in range(n_splits):
                    end = start + fold_size + (1 if fold < remainder else 0)
                    Xs.append(series[start:end])
                    ys.append(y[i])  # Repeat contextual target
                    start = end
        
        return Xs, ys

    def _make_indices(self, Ns):
        """ makes indices for cross validation """
        n_splits = self.n_splits
        cv = []
        
        for fold in range(n_splits):
            test_indices = []
            train_indices = []
            
            for series_idx in range(Ns):
                base = series_idx * n_splits
                
                # Test: the fold-th segment of each series
                test_indices.append(base + fold)
                
                # Train: all segments except the fold-th
                for f in range(n_splits):
                    if f != fold:
                        train_indices.append(base + f)
            
            cv.append((train_indices, test_indices))
        
        return cv


def temporal_split(X, y, test_size=0.25):
    """
    Split time series or sequence data along the time axis.
    Test data is drawn from the end of each series / sequence

    Parameters
    ----------
    X : array-like, shape [n_series, ...]
       Time series data and (optionally) contextual data
    y : array-like shape [n_series, ]
        target vector
    test_size : float
        between 0 and 1, amount to allocate to test

    Returns
    -------
    X_train : array-like, shape [n_series, ]
    X_test : array-like, shape [n_series, ]
    y_train :  array-like, shape [n_series, ]
    y_test :  array-like, shape [n_series, ]

    """

    if test_size <= 0. or test_size >= 1.:
        raise ValueError("temporal_split: test_size must be >= 0.0 and <= 1.0"
                         " (was %.1f)" %test_size)

    Ns = len(y)  # number of series
    check_ts_data(X, y)
    Xt, Xc = get_ts_data_parts(X)

    train_size = 1. - test_size

    train_ind = [np.arange(0, int(train_size * len(Xt[i]))) for i in range(Ns)]
    test_ind = [np.arange(len(train_ind[i]), len(Xt[i])) for i in range(Ns)]

    X_train = [Xt[i][train_ind[i]] for i in range(Ns)]
    X_test = [Xt[i][test_ind[i]] for i in range(Ns)]

    if Xc is not None:
        X_train = TS_Data(X_train, Xc)
        X_test = TS_Data(X_test, Xc)

    if len(np.atleast_1d(y[0])) == len(Xt[0]):
        # y is a time series
        y_train = [y[i][train_ind[i]] for i in range(Ns)]
        y_test = [y[i][test_ind[i]] for i in range(Ns)]
    else:
        # y is contextual
        y_train = y
        y_test = y

    return X_train, X_test, y_train, y_test
