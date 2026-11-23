"""Stage 1 clusterings built on the bacterium × gene structure: known hierarchies and data-driven 2D.

All return nested partitions, coarse to fine (features × levels labels).
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

from methods.clustering.aggregation import mean, standardized_ranks
from methods.clustering.bernoulli_join import BernoulliJoin
from methods.clustering.bernoulli_join.leiden import renumber_by_first_feature
from methods.clustering.bernoulli_join.phi_graph import phi_edges

TAXONOMY_RANKS = ("species", "genus", "family", "order", "class", "phylum")


@dataclass(frozen=True)
class TaxonomyHierarchy:
    """Collapse all genes of the bacteria sharing a taxon, at several ranks (genes merged)."""
    ranks: tuple = ("family", "genus", "species")

    def fit(self, X, context):
        """One level per rank, coarse to fine.

        Args:
            X: Samples × features matrix (unused).
            context: FeatureContext with taxonomy codes.

        Returns:
            labels (features × ranks), empty info.
        """
        groups = taxon_groups(context.taxonomy)
        return np.column_stack([groups[:, TAXONOMY_RANKS.index(rank)] for rank in self.ranks]), {}


@dataclass(frozen=True)
class TaxonomyGeneHierarchy:
    """Keep the gene and coarsen the bacterium along the taxonomy: gene ⊇ (family, gene) ⊇ (genus, gene) ⊇ (species, gene)."""
    ranks: tuple = ("family", "genus", "species")

    def fit(self, X, context):
        """Gene level, then one (taxon, gene) level per rank.

        Args:
            X: Samples × features matrix (unused).
            context: FeatureContext with axes and taxonomy codes.

        Returns:
            labels (features × (1 + ranks)), empty info.
        """
        gene = context.axes[:, 1]
        groups = taxon_groups(context.taxonomy)
        levels = [gene] + [pair_labels(groups[:, TAXONOMY_RANKS.index(rank)], gene) for rank in self.ranks]
        return np.column_stack(levels), {}


@dataclass(frozen=True)
class PhiComponents:
    """Connected components of the |phi| graph at increasing thresholds (single linkage)."""
    thresholds: tuple = (.70, .80, .90)
    workers: int = 4

    def fit(self, X, context):
        """Components per threshold; a higher threshold only splits components (nested).

        Args:
            X: Samples × features matrix.
            context: FeatureContext; its graph is used if it reaches the lowest threshold.

        Returns:
            labels (features × thresholds), info with the number of components per level.
        """
        lowest = min(self.thresholds)
        if context.graph is not None and context.graph_threshold <= lowest:
            i, j, phi = context.graph
        else:
            i, j, phi = phi_edges(X, lowest, self.workers)
        weight = np.abs(phi)
        levels = []
        for threshold in sorted(self.thresholds):
            keep = weight >= np.float32(threshold)
            adjacency = sparse.coo_matrix((np.ones(keep.sum(), np.int8), (i[keep], j[keep])), shape=(X.shape[1],) * 2)
            levels.append(renumber_by_first_feature(connected_components(adjacency, directed=False)[1]))
        return np.column_stack(levels), dict(n_components=[int(level.max()) + 1 for level in levels])


@dataclass(frozen=True)
class BlockCoClustering:
    """Blocks of (bacteria group × gene group).

    Bacteria: average-linkage clustering of their collapsed profiles with distance
    1 - Spearman, cut at several heights (coarse to fine). Genes: Bernoulli-join on the
    gene-collapsed detections (a gene is detected when any of its cells is).
    """
    heights: tuple = (.70, .50, .30)
    gene_join: BernoulliJoin = BernoulliJoin()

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
        i, j, phi = phi_edges(detected, self.gene_join.threshold, self.gene_join.workers)
        groups, info = self.gene_join.partition(i, j, phi, len(genes))
        return groups[column], info


def taxon_groups(taxonomy):
    """Nested group label per rank; an unknown taxon falls back to the group of the next finer rank.

    Args:
        taxonomy: features × 6 taxon codes (species ... phylum), -1 if unknown.

    Returns:
        features × 6 integer group labels, nested from phylum (coarse) to species (fine).
    """
    groups = np.empty_like(taxonomy)
    groups[:, 0] = taxonomy[:, 0]
    for rank in range(1, taxonomy.shape[1]):
        known = taxonomy[:, rank] >= 0
        offset = taxonomy[:, rank].max() + 1
        groups[:, rank] = np.where(known, taxonomy[:, rank], offset + groups[:, rank - 1])
    return groups


def pair_labels(first, second):
    """One label per distinct (first, second) pair.

    Args:
        first, second: Integer labels per feature.

    Returns:
        Integer labels of the pairs.
    """
    return np.unique(np.column_stack((first, second)), axis=0, return_inverse=True)[1].ravel()
