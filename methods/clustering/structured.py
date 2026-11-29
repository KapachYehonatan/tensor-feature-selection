"""Stage 1 data-driven 2D clustering on the bacterium × gene structure: blocks of bacteria groups × gene groups."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from methods.clustering.aggregation import mean, standardized_ranks
from methods.clustering.bernoulli_join import BernoulliJoin
from methods.clustering.bernoulli_join.phi_graph import phi_edges


@dataclass(frozen=True)
class BlockCoClustering:
    """Blocks of (bacteria group × gene group).

    Bacteria: average-linkage clustering of their collapsed profiles with distance
    1 - Spearman, cut at one or more heights (coarse to fine). Genes: Bernoulli-join on the
    gene-collapsed detections (a gene is detected when any of its cells is).
    """
    heights: tuple = (.30,)
    gene_join: BernoulliJoin = BernoulliJoin()
    workers: int = 4

    def fit(self, X, context):
        """One block partition per bacteria cut; the gene partition is shared (nested).

        Args:
            X: Samples × features matrix.
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × heights), info with group counts.
        """
        bacterium, gene = context.axes[:, 0], context.axes[:, 1]
        bacteria_groups = self.bacteria_levels(X, bacterium)
        gene_group, gene_info = self.gene_groups(X, gene)
        levels = [pair_labels(groups, gene_group) for groups in bacteria_groups]
        info = dict(bacteria_groups=[int(len(np.unique(groups))) for groups in bacteria_groups],
                    gene_groups=int(len(np.unique(gene_group))), gene_join=gene_info)
        return np.column_stack(levels), info

    def bacteria_levels(self, X, bacterium):
        """Bacteria group of every feature at each height.

        Args:
            X: Samples × features matrix.
            bacterium: Bacterium index per feature.

        Returns:
            List of label arrays (one per height, per feature).
        """
        profiles, bacteria = mean(X, bacterium)
        ranks = standardized_ranks(profiles.toarray())
        distance = 1 - ranks.T @ ranks / X.shape[0]
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(np.clip(distance, 0, 2), checks=False), method="average")
        position = np.searchsorted(bacteria, bacterium)
        return [fcluster(tree, t=height, criterion="distance")[position] for height in self.heights]

    def gene_groups(self, X, gene):
        """Gene group of every feature from the gene-collapsed detections.

        Args:
            X: Samples × features matrix.
            gene: Gene index per feature.

        Returns:
            labels per feature, join info.
        """
        genes, column = np.unique(gene, return_inverse=True)
        membership = sparse.csr_matrix((np.ones(len(gene)), (np.arange(len(gene)), column)), shape=(len(gene), len(genes)))
        detected = (sparse.csr_matrix(X > 0, dtype=np.float64) @ membership).tocsr()
        i, j, phi = phi_edges(detected, self.gene_join.threshold, self.workers)
        groups, info = self.gene_join.partition(i, j, phi, len(genes))
        return groups[column], info


def pair_labels(first, second):
    """One label per distinct (first, second) pair.

    Args:
        first, second: Integer labels per feature.

    Returns:
        Integer labels of the pairs.
    """
    return np.unique(np.column_stack((first, second)), axis=0, return_inverse=True)[1].ravel()
