"""
This module is for preprocessing time series data.
"""
# Author: David Burns
# License: BSD

import numpy as np
from sklearn.base import BaseEstimator

from .base import TS_Data
from .util import get_ts_data_parts, check_ts_data_with_ts_target
from .transform import XyTransformerMixin, expand_variables_to_segments

__all__ = ['TargetRunLengthEncoder']

class TargetRunLengthEncoder(BaseEstimator, XyTransformerMixin):
    """
    Takes a data set with a categorical target variable encoded as a time series and transforms it
    with run length encoding (RLE) of the target variable

    RLE finds contiguous runs of the same target value within the input data and derives the
    transformed data set from the amalgum of all contiguous runs of all target classes from all
    series in the input data.

    This is useful for generating "pure" series with no mixing of target variables from datasets
    that encode the target variable as a series (e.g. MHEALTH and PAMAP2)

    Note that ``seglearn`` can handle datasets with target variables encoded as a series natively
    (using ``SegmentXY``) and so this preprocessing is not required but may be helpful for some tasks.
    Effectively it will let you use ``SegmentX`` on datasets that would otherwise require ``SegmentXY``.

    Parameters
    ----------
    min_length : integer > 1
        minimum number of samples in a run for it to be included in the transformed data
    """

    def __init__(self, min_length=200):
        """TODO: Implement this function"""
        self.min_length = min_length

    def _validate_params(self):
        """TODO: Implement this function"""
        if not isinstance(self.min_length, int) or self.min_length < 2:
            raise ValueError("min_length must be an integer >= 2")

    def fit(self, X, y=None):
        """
        Fit the transform

        Parameters
        ----------
        X : array-like, shape [n_series, ...]
            Time series data and (optionally) contextual data
        y : None
            There is no need of a target in a transformer, yet the pipeline API requires
            this parameter.

        Returns
        -------
        self : object
            Returns self.
        """
        """TODO: Implement this function"""
        self._validate_params()
        return self

    def transform(self, X, y, sample_weight=None):
        """
        Transforms the time series data with run length encoding of the target variable
        Note this transformation changes the number of samples in the data
        If sample_weight is provided, it is transformed to align to the new target encoding


        Parameters
        ----------
        X : array-like, shape [n_series, ...]
           Time series data and (optionally) contextual data
        y : array-like shape [n_series, ...]
            target variable encoded as a time series
        sample_weight : array-like shape [n_series], default = None
            sample weights

        Returns
        -------
        Xt : array-like, shape [n_rle_series, ]
            transformed time series data
        yt : array-like, shape [n_rle_series]
            target values for each series
        sample_weight_new : array-like shape [n_rle_series]
            sample weights
        """
        """TODO: Implement this function"""
        self._validate_params()
        
        # Get time series data parts
        X, y, _ = get_ts_data_parts(X, y)
        
        # Transform each series
        Xt_list = []
        yt_list = []
        sw_list = []
        
        for i in range(len(X)):
            X_t, y_t = self._transform(X[i], y[i])
            Xt_list.extend(X_t)
            yt_list.extend(y_t)
            
            # Handle sample weights - each run gets the weight of the original series
            if sample_weight is not None:
                sw_list.extend([sample_weight[i]] * len(X_t))
        
        Xt = np.array(Xt_list)
        yt = np.array(yt_list)
        
        if sample_weight is not None:
            sample_weight_new = np.array(sw_list)
            return Xt, yt, sample_weight_new
        else:
            return Xt, yt

    def _rle(self, a):
        """
        rle implementation credit to Thomas Browne from his SOF post Sept 2015

        Parameters
        ----------
        a : array, shape[n,]
            input vector

        Returns
        -------
        z : array, shape[nt,]
            run lengths
        p : array, shape[nt,]
            start positions of each run
        ar : array, shape[nt,]
            values for each run
        """
        """TODO: Implement this function"""
        a = np.asarray(a)
        # Find where values change using diff
        # Changes occur where diff is non-zero
        # We need to detect start and end of runs
        # Pad with sentinel values to capture first and last runs
        changes = np.diff(np.concatenate([[a[0]], a, [a[-1]]]))
        # Find starts (where change from previous element)
        starts = np.where(changes[:-1] != 0)[0]
        # Find ends (where change to next element) - these are start positions for next run
        ends = np.concatenate([starts[1:], [len(a)]])
        
        # Run lengths
        z = ends - starts
        # Start positions
        p = starts
        # Values for each run
        ar = a[p]
        
        return z, p, ar

    def _transform(self, X, y):
        """
        Transforms single series
        """
        """TODO: Implement this function"""
        # Get RLE of y
        z, p, ar = self._rle(y)
        
        # Filter by min_length
        mask = z >= self.min_length
        z = z[mask]
        p = p[mask]
        ar = ar[mask]
        
        # Extract the corresponding segments from X
        Xt = []
        yt = []
        for i in range(len(z)):
            start = p[i]
            length = z[i]
            Xt.append(X[start:start + length])
            yt.append(ar[i])
        
        return Xt, yt







