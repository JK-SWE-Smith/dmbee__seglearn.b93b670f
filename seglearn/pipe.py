"""
This module is an sklearn compatible pipeline for machine learning
time series data and sequences using a sliding window segmentation
"""
# Author: David Burns
# License: BSD

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from .transform import XyTransformerMixin, Segment
from .util import segmented_prediction_to_series


class Pype(Pipeline):
    """
    This pipeline extends the sklearn Pipeline to support transformers that change X, y,
    sample_weight, and the number of samples.

    It also adds some new options for setting hyper-parameters with callables and in reference to
    other parameters (see examples).

    Parameters
    ----------
    steps : list
        List of (name, transform) tuples (implementing fit/transform) that are chained, in the
        order in which they are chained, with the last object an estimator.
    scorer : sklearn scorer object
    memory : currently not implemented

    Attributes
    ----------
    N_train : number of training samples - available after calling fit method
    N_test : number of testing samples - available after calling predict, or score methods

    Examples
    --------

    >>> from seglearn.transform import FeatureRep, SegmentX
    >>> from seglearn.pipe import Pype
    >>> from seglearn.datasets import load_watch
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.preprocessing import StandardScaler
    >>> data = load_watch()
    >>> X = data['X']
    >>> y = data['y']
    >>> pipe = Pype([('segment', SegmentX()),
    >>>              ('features', FeatureRep()),
    >>>              ('scaler', StandardScaler()),
    >>>              ('rf', RandomForestClassifier())])
    >>> pipe.fit(X, y)
    >>> print(pipe.score(X, y))

    """

    def __init__(self, steps, scorer=None, memory=None):
        self.scorer = scorer
        self.memory = memory
        self.N_train = None
        self.N_test = None
        super(Pype, self).__init__(steps)

    def fit(self, X, y=None, **fit_params):
        """
        Fit the model

        Fit all the transforms one after the other and transform the
        data, then fit the transformed data using the final estimator.

        Parameters
        ----------
        X : iterable
            Training data. Must fulfill input requirements of first step of the
            pipeline.
        y : iterable, default=None
            Training targets. Must fulfill label requirements for all steps of
            the pipeline.
        **fit_params : dict of string -> object
            Parameters passed to the ``fit`` method of each step, where
            each parameter name is prefixed such that parameter ``p`` for step
            ``s`` has key ``s__p``.

        Returns
        -------
        self : Pipeline
            This estimator
        """
        X, y, fit_params = self._fit(X, y, **fit_params)
        self.N_train = X.shape[0]
        return self

    def _fit(self, X, y=None, **fit_params):
        """Fit all the transforms in sequence, storing the transformed data"""
        # Set params first (for callable and reference params)
        self._set_params_recursive('fit', **fit_params)
        
        # Iterate through all but the last step (which is the estimator)
        for step_idx, (name, transformer) in enumerate(self.steps[:-1]):
            if transformer is None:
                continue
            # Get fit_params for this step
            step_params = self._get_fit_params(prefix=name, fit_params=fit_params)
            # Fit and transform
            X, y = transformer.fit_transform(X, y, **step_params)
        
        # Fit the final estimator
        final_step = self.steps[-1]
        if final_step[1] is not None:
            final_params = self._get_fit_params(prefix=final_step[0], fit_params=fit_params)
            final_step[1].fit(X, y, **final_params)
        
        return X, y, fit_params

    def _transform(self, X, y=None, sample_weight=None):
        """Apply all transforms in sequence"""
        for step_idx, (name, transformer) in enumerate(self.steps[:-1]):
            if transformer is None:
                continue
            X, y = transformer.transform(X, y)
        return X, y, sample_weight

    def transform(self, X, y=None):
        """
        Apply transforms, and transform with the final estimator
        This also works where final estimator is ``None``: all prior
        transformations are applied.

        Parameters
        ----------
        X : iterable
            Data to transform. Must fulfill input requirements of first step
            of the pipeline.
        y : array-like
            Target

        Returns
        -------
        Xt : array-like, shape = [n_samples, n_transformed_features]
            Transformed data
        yt : array-like, shape = [n_samples]
            Transformed target
        """
        X, y, _ = self._transform(X, y)
        return X, y

    def fit_transform(self, X, y=None, **fit_params):
        """
        Fit the model and transform with the final estimator
        Fits all the transforms one after the other and transforms the
        data, then uses fit_transform on transformed data with the final
        estimator.

        Parameters
        ----------
        X : iterable
            Training data. Must fulfill input requirements of first step of the
            pipeline.
        y : iterable, default=None
            Training targets. Must fulfill label requirements for all steps of
            the pipeline.
        **fit_params : dict of string -> object
            Parameters passed to the ``fit`` method of each step, where
            each parameter name is prefixed such that parameter ``p`` for step
            ``s`` has key ``s__p``.

        Returns
        -------
        Xt : array-like, shape = [n_samples, n_transformed_features]
            Transformed samples
        yt : array-like, shape = [n_samples]
            Transformed target
        """
        # Set params first
        self._set_params_recursive('fit', **fit_params)
        
        # Fit and transform through all but last step
        for step_idx, (name, transformer) in enumerate(self.steps[:-1]):
            if transformer is None:
                continue
            step_params = self._get_fit_params(prefix=name, fit_params=fit_params)
            X, y = transformer.fit_transform(X, y, **step_params)
        
        self.N_train = X.shape[0]
        
        # Fit transform on final estimator
        final_step = self.steps[-1]
        if final_step[1] is not None:
            final_params = self._get_fit_params(prefix=final_step[0], fit_params=fit_params)
            X, y = final_step[1].fit_transform(X, y, **final_params)
        
        return X, y

    def predict(self, X):
        """
        Apply transforms to the data, and predict with the final estimator

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        Returns
        -------
        yp : array-like
            Predicted transformed target
        """
        X, _, _ = self._transform(X)
        self.N_test = X.shape[0]
        return self.steps[-1][1].predict(X)

    def transform_predict(self, X, y):
        """
        Apply transforms to the data, and predict with the final estimator.
        Unlike predict, this also returns the transformed target

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.
        y : array-like
            target

        Returns
        -------
        yt : array-like
            Transformed target
        yp : array-like
            Predicted transformed target
        """
        X, y, _ = self._transform(X, y)
        self.N_test = X.shape[0]
        yp = self.steps[-1][1].predict(X)
        return y, yp

    def score(self, X, y=None, sample_weight=None):
        """
        Apply transforms, and score with the final estimator

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.
        y : iterable, default=None
            Targets used for scoring. Must fulfill label requirements for all
            steps of the pipeline.
        sample_weight : array-like, default=None
            If not None, this argument is passed as ``sample_weight`` keyword
            argument to the ``score`` method of the final estimator.

        Returns
        -------
        score : float
        """
        if self.scorer is not None:
            yp = self.predict(X)
            return self.scorer(y, yp, sample_weight=sample_weight)
        else:
            X, y, sample_weight = self._transform(X, y, sample_weight)
            self.N_test = X.shape[0]
            return self.steps[-1][1].score(X, y, sample_weight=sample_weight)

    def predict_proba(self, X):
        """
        Apply transforms, and predict_proba of the final estimator

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        Returns
        -------
        y_proba : array-like, shape = [n_samples, n_classes]
            Predicted probability of each class
        """
        X, _, _ = self._transform(X)
        self.N_test = X.shape[0]
        return self.steps[-1][1].predict_proba(X)

    def decision_function(self, X):
        """
        Apply transforms, and decision_function of the final estimator

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        Returns
        -------
        y_score : array-like, shape = [n_samples, n_classes]
        """
        X, _, _ = self._transform(X)
        self.N_test = X.shape[0]
        return self.steps[-1][1].decision_function(X)

    def predict_log_proba(self, X):
        """
        Apply transforms, and predict_log_proba of the final estimator

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        Returns
        -------
        y_score : array-like, shape = [n_samples, n_classes]
        """
        X, _, _ = self._transform(X)
        self.N_test = X.shape[0]
        return self.steps[-1][1].predict_log_proba(X)

    def predict_as_series(self, X):
        """
        Returns predictions in a list, grouping predictions based on the series they were derived from

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        Returns
        -------
        yp : list
            Predictions
        """
        segmenter = self._get_segmenter()
        if segmenter is None:
            raise ValueError("No Segment transformer found in pipeline")
        
        # Get the indices that map back to original series
        X, _, _ = self._transform(X)
        self.N_test = X.shape[0]
        
        # Get the segmenter from the fitted pipeline
        fitted_segmenter = self.named_steps[segmenter]
        
        # Get the order
        if hasattr(fitted_segmenter, 'order_'):
            order = fitted_segmenter.order_
        else:
            order = np.arange(X.shape[0])
        
        yp = self.steps[-1][1].predict(X)
        
        # Group predictions by original series
        yp_series = []
        start = 0
        for i in range(len(order) - 1):
            if order[i+1] <= order[i]:
                yp_series.append(yp[start:i+1])
                start = i + 1
        yp_series.append(yp[start:])
        
        return yp_series

    def predict_unsegmented(self, X, categorical_target=False):
        """
        Generates predictions for each time series on the same sampling as the original series, by resampling
        a prediction performed with sliding window segmentation

        Requires that one of the Segment transforms be part of the pipeline

        See plot_feature_rep.py example

        Parameters
        ----------
        X : iterable
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.

        categorical_target : boolean
            Set to True for classification problems, and false for regression problems

        Returns
        -------
        yp : iterable
            Time series predictions on the same sampling as X

        """
        segmenter = self._get_segmenter()
        if segmenter is None:
            raise ValueError("No Segment transformer found in pipeline")
        
        # Get predictions
        Xt, _, _ = self._transform(X)
        self.N_test = Xt.shape[0]
        yp = self.steps[-1][1].predict(Xt)
        
        # Get the fitted segmenter
        fitted_segmenter = self.named_steps[segmenter]
        
        # Use utility function to convert segmented predictions back to series
        return segmented_prediction_to_series(X, yp, fitted_segmenter, categorical_target)

    def _get_segmenter(self):
        """Find and return the name of the Segment transformer in the pipeline"""
        for name, transformer in self.steps:
            if transformer is not None and isinstance(transformer, Segment):
                return name
        return None

    def set_params(self, **params):
        """
        Set the parameters of this estimator.
        Valid parameter keys can be listed with ``get_params()``.

        Returns
        -------
        self
        """
        return self._set_params_recursive('set', **params)
