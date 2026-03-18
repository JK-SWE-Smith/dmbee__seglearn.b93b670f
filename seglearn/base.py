"""
This module has some base classes for time series data
"""

# Author: David Burns
# License: BSD

import numpy as np

__all__ = ['TS_Data']


class TS_Data(object):
    """
    Iterable/indexable class for time series data with context data
    Numpy arrays are sufficient time series data alone is needed

    Parameters
    ----------
    ts_data : array-like, shape (N, )
        time series data
    context_data : array-like (N, )
        contextual data

    """

    def __init__(self, ts_data, context_data):
        """TODO: Implement this function"""
        self.ts_data = np.asarray(ts_data)
        self.context_data = np.asarray(context_data)
        self._index = 0

    @classmethod
    def from_df(cls, df):
        """TODO: Implement this function"""
        if hasattr(df, 'iloc'):
            # pandas DataFrame
            ts_data = df.iloc[:, 0].values
            context_data = df.iloc[:, 1].values
        elif isinstance(df, np.ndarray):
            # numpy array
            ts_data = df[:, 0]
            context_data = df[:, 1]
        else:
            raise ValueError("Input must be a DataFrame or array-like")
        return cls(ts_data, context_data)

    def __iter__(self):
        """TODO: Implement this function"""
        self._index = 0
        return self

    def __getitem__(self, indices):
        """TODO: Implement this function"""
        return self.ts_data[indices], self.context_data[indices]

    def __next__(self):
        """TODO: Implement this function"""
        if self._index >= len(self):
            raise StopIteration
        result = (self.ts_data[self._index], self.context_data[self._index])
        self._index += 1
        return result

    def __len__(self):
        """TODO: Implement this function"""
        return len(self.ts_data)

