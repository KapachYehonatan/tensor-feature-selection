"""A method is one choice per pipeline stage."""
from dataclasses import dataclass
from typing import Callable

from methods.clustering.aggregation import mean
from methods.selection import flat, rank_features
from methods.statistical_tests import larger_is_stronger


@dataclass(frozen=True)
class Method:
    """One feature-selection pipeline.

    clustering: stage 1, e.g. AxisCollapse("gene") or BernoulliJoin().
    aggregation: stage 1, turns each cluster into one feature, e.g. mean.
    level: which level of a hierarchical clustering to use (-1 = finest).
    selection: stage 2, e.g. flat or partial(correlation_filter, threshold=.8).
    test: stage 3, e.g. mann_whitney or bins_evalue.
    correction: stage 4, e.g. partial(by, alpha=.10).
    count_filtered: if True, the correction family is the full supplied feature
        catalog, with prevalence-filtered features counted as null evidence.
    """
    name: str
    clustering: object
    test: Callable
    correction: Callable
    selection: Callable = flat
    count_filtered: bool = False
    aggregation: Callable = mean
    level: int = -1


def select_features(method, Z_train, ids, evidence, n_hypotheses, rank_limit):
    """Stages 2 and 4 on given stage 3 evidence: rank, select and correct.

    Args:
        method: The Method.
        Z_train: Training samples × clusters matrix.
        ids: Cluster label per column (breaks ranking ties).
        evidence: P-values or log e-values per column.
        n_hypotheses: Size of the corrected family.
        rank_limit: Length of the ranking kept for Top-K prediction.

    Returns:
        ranking, discoveries (column positions in Z).
    """
    order = rank_features(evidence, ids, larger_is_stronger(method.test))
    correct = lambda values: method.correction(values, n_hypotheses)
    return method.selection(Z_train, order, evidence, correct, rank_limit)


def family_size(method, n_tested, n_catalog):
    """Number of hypotheses the correction controls.

    Args:
        method: The Method.
        n_tested: Number of tested clusters.
        n_catalog: Number of features in the full supplied catalog.

    Returns:
        n_catalog if the method counts filtered features, else n_tested.
    """
    return n_catalog if method.count_filtered else n_tested
