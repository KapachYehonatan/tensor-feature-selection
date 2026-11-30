"""Stage 1 agglomerative clustering of the features of each bacterium, on Spearman correlations.

Both procedures ignore the sign of correlations and return nested levels, calibrated so that
two single features merge iff |rho| >= r:
    SquaredWard: Ward's method on the maps u u', where the distance is sqrt(2 (1 - rho^2)).
    LatentComponentJoin: greedy merging by the loss of first-component homogeneity (a scalable
        ClustOfVar); candidates are nearest neighbours, clusters are summarized by their PC1.
Here u is a feature's standardized ranks over the fitting samples divided by sqrt(n), so the
Spearman correlation of two features is u_j' u_l. Definitions: docs/stages/1_clustering.md;
validated against exact ClustOfVar in E7 and E7b (docs/research_log.md).
"""
from dataclasses import dataclass
import heapq

from numba import njit
import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster

from methods.clustering.aggregation import cluster_members, standardized_ranks


@dataclass(frozen=True)
class SquaredWard:
    """Ward's method on squared Spearman correlations, within each bacterium."""
    correlations: tuple = (.5, .7, .9)  # |rho| at which two single features merge, coarse to fine
    workers: int = 4  # required by the runner; threads come from the environment

    def fit(self, X, context):
        """Cluster the features of every bacterium.

        Args:
            X: Samples × features matrix (fitting samples only).
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × levels, coarse to fine), info per level.
        """
        labels = per_bacterium(X, context.axes[:, 0], lambda U: ward_levels(U, self.correlations),
                               len(self.correlations))
        return labels, dict(levels=level_info(labels))


@dataclass(frozen=True)
class LatentComponentJoin:
    """Greedy merging by first-component homogeneity loss (scalable ClustOfVar), within each bacterium."""
    correlations: tuple = (.5, .7, .9)  # |rho| at which two single features merge, coarse to fine
    n_neighbours: int = 50
    workers: int = 4  # required by the runner; threads come from the environment

    def fit(self, X, context):
        """Cluster the features of every bacterium.

        Args:
            X: Samples × features matrix (fitting samples only).
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × levels, coarse to fine), info per level.
        """
        taus = [1 - r for r in self.correlations]
        labels = per_bacterium(X, context.axes[:, 0],
                               lambda U: latent_component_merges(U, nearest_neighbours(U, self.n_neighbours), taus),
                               len(self.correlations))
        return labels, dict(levels=level_info(labels))


def per_bacterium(X, bacterium, cluster, n_levels):
    """Cluster the features of each bacterium separately; features of different bacteria never share a cluster.

    Args:
        X: Samples × features matrix (fitting samples only).
        bacterium: Bacterium index per feature.
        cluster: Function U -> labels (features × n_levels), where U is samples × the varying
            features of one bacterium, with unit columns (Spearman = U'U).
        n_levels: Number of levels.

    Returns:
        labels (features × n_levels), consecutive integers per level.
    """
    X = sparse.csc_matrix(X)
    n = X.shape[0]
    labels = np.empty((X.shape[1], n_levels), dtype=np.int64)
    offsets = np.zeros(n_levels, dtype=np.int64)
    for members in cluster_members(bacterium)[1]:
        U = standardized_ranks(X[:, members].toarray()) / np.sqrt(n)
        varies = U.any(axis=0)
        # Constant features stay singletons (negative labels never collide with cluster labels)
        local = np.empty((len(members), n_levels), dtype=np.int64)
        local[~varies] = -1 - np.arange(np.sum(~varies))[:, None]
        local[varies] = cluster(U[:, varies]) if varies.sum() > 1 else 0
        for level in range(n_levels):
            ids, inverse = np.unique(local[:, level], return_inverse=True)
            labels[members, level] = inverse.ravel() + offsets[level]
            offsets[level] += len(ids)
    return labels


def level_info(labels):
    """Number of clusters and singleton fraction of every level.

    Args:
        labels: features × levels.

    Returns:
        List of dicts, one per level.
    """
    info = []
    for column in labels.T:
        sizes = np.bincount(column)
        sizes = sizes[sizes > 0]
        info.append(dict(n_clusters=int(len(sizes)), singleton_fraction=float(np.mean(sizes == 1))))
    return info


# ---------- Squared-correlation Ward ----------

def squared_ward_tree(U, block=2000):
    """Ward tree on distances sqrt(2 (1 - rho^2)), the Euclidean distances between the maps u u'.

    Args:
        U: Samples × features unit rank vectors.
        block: Features whose correlations are computed at once.

    Returns:
        scipy linkage matrix.
    """
    d = U.shape[1]
    condensed = np.empty(d * (d - 1) // 2)
    position = 0
    # Condensed order: for each feature, its distances to all later features
    for start in range(0, d, block):
        rho = U[:, start:start + block].T @ U[:, start:]
        for i in range(rho.shape[0]):
            row = rho[i, i + 1:]
            condensed[position:position + len(row)] = np.sqrt(np.clip(2 * (1 - row ** 2), 0, None))
            position += len(row)
    return ward_linkage(condensed, d)


def ward_linkage(condensed, n):
    """scipy's linkage(condensed, "ward"), computed in place: the same tree with half the memory.

    scipy's nearest-neighbour chain copies the distances; this one overwrites them, so the
    input is destroyed. Each step repeats scipy's arithmetic, so the trees are identical.

    Args:
        condensed: Condensed Euclidean distances (float64), overwritten.
        n: Number of observations.

    Returns:
        scipy linkage matrix.
    """
    tree = nn_chain_ward(condensed, n)
    tree = tree[np.argsort(tree[:, 2], kind="mergesort")]
    relabel(tree, n)
    return tree


@njit(cache=True)
def condensed_index(n, i, j):
    """Position of the pair (i, j), i != j, in a condensed distance vector of n observations."""
    if i < j:
        return n * i - (i * (i + 1)) // 2 + (j - i - 1)
    return n * j - (j * (j + 1)) // 2 + (i - j - 1)


@njit(cache=True)
def nn_chain_ward(D, n):
    """Nearest-neighbour chain Ward agglomeration on condensed distances D (modified in place), as scipy's nn_chain.

    Args:
        D: Condensed distances.
        n: Number of observations.

    Returns:
        Unsorted merges (n - 1) × 4: the two clusters by representative, distance, size.
    """
    tree = np.empty((n - 1, 4))
    size = np.ones(n, dtype=np.int64)
    chain = np.empty(n, dtype=np.int64)
    chain_length = 0
    y = 0
    for k in range(n - 1):
        if chain_length == 0:
            chain_length = 1
            for i in range(n):
                if size[i] > 0:
                    chain[0] = i
                    break
        # Follow nearest neighbours until two clusters are each other's nearest neighbour
        while True:
            x = chain[chain_length - 1]
            if chain_length > 1:
                y = chain[chain_length - 2]  # preferred on ties, so the chain never cycles
                current_min = D[condensed_index(n, x, y)]
            else:
                current_min = np.inf
            for i in range(n):
                if size[i] == 0 or x == i:
                    continue
                dist = D[condensed_index(n, x, i)]
                if dist < current_min:
                    current_min = dist
                    y = i
            if chain_length > 1 and y == chain[chain_length - 2]:
                break
            chain[chain_length] = y
            chain_length += 1
        # Merge x into y; the merged cluster keeps the index y
        chain_length -= 2
        if x > y:
            x, y = y, x
        nx, ny = size[x], size[y]
        tree[k, 0], tree[k, 1], tree[k, 2], tree[k, 3] = x, y, current_min, nx + ny
        size[x] = 0
        size[y] = nx + ny
        # Lance-Williams update of the Ward distances to the merged cluster
        for i in range(n):
            ni = size[i]
            if ni == 0 or i == y:
                continue
            d_xi = D[condensed_index(n, i, x)]
            d_yi = D[condensed_index(n, i, y)]
            t = 1.0 / (nx + ny + ni)
            D[condensed_index(n, i, y)] = np.sqrt((ni + nx) * t * d_xi * d_xi + (ni + ny) * t * d_yi * d_yi
                                                  - ni * t * current_min * current_min)
    return tree


@njit(cache=True)
def relabel(tree, n):
    """Name the merges of a distance-sorted tree as scipy does: cluster n + k is the k-th merge (union-find).

    Args:
        tree: Sorted merges, modified in place.
        n: Number of observations.
    """
    parent = np.arange(2 * n - 1)
    size = np.ones(2 * n - 1, dtype=np.int64)
    for k in range(n - 1):
        roots = [int(tree[k, 0]), int(tree[k, 1])]
        for side in range(2):
            root = roots[side]
            while parent[root] != root:
                root = parent[root]
            roots[side] = root
        first, second = min(roots[0], roots[1]), max(roots[0], roots[1])
        tree[k, 0], tree[k, 1] = first, second
        parent[first] = parent[second] = n + k
        size[n + k] = size[first] + size[second]
        tree[k, 3] = size[n + k]


def ward_levels(U, correlations):
    """Cuts of the squared-correlation Ward tree where two single features merge iff |rho| >= r.

    Args:
        U: Samples × features unit rank vectors.
        correlations: Levels r, coarse to fine.

    Returns:
        labels (features × levels).
    """
    tree = squared_ward_tree(U)
    return np.column_stack([fcluster(tree, t=np.sqrt(2 * (1 - r ** 2)), criterion="distance")
                            for r in correlations])


# ---------- Latent-component agglomeration ----------

def nearest_neighbours(U, k, block=2000):
    """The k features with the largest rho^2 to each feature, symmetrized.

    Args:
        U: Samples × features unit rank vectors.
        k: Neighbours per feature.
        block: Features whose correlations are computed at once.

    Returns:
        List of neighbour sets, one per feature.
    """
    d = U.shape[1]
    k = min(k, d - 1)
    neighbours = [set() for _ in range(d)]
    for start in range(0, d, block):
        rho2 = (U[:, start:start + block].T @ U) ** 2
        rho2[np.arange(rho2.shape[0]), np.arange(start, start + rho2.shape[0])] = -1  # not its own neighbour
        top = np.argpartition(-rho2, k - 1, axis=1)[:, :k]
        for i, row in enumerate(top):
            for j in row:
                neighbours[start + i].add(int(j))
                neighbours[int(j)].add(start + i)
    return neighbours


def rank1_merged(mu_a, v_a, mu_b, v_b):
    """Top eigenvalue of mu_a v_a v_a' + mu_b v_b v_b': never above the exact merged eigenvalue.

    Args:
        mu_a, v_a, mu_b, v_b: Top eigenvalues and unit PC1 directions of two clusters.

    Returns:
        Estimated merged eigenvalue.
    """
    c2 = (v_a @ v_b) ** 2
    return (mu_a + mu_b) / 2 + np.sqrt((mu_a - mu_b) ** 2 / 4 + mu_a * mu_b * c2)


def rank1_direction(mu_a, v_a, mu_b, v_b):
    """Unit top eigenvector of mu_a v_a v_a' + mu_b v_b v_b', the merged cluster's PC1 summary.

    Args:
        mu_a, v_a, mu_b, v_b: Top eigenvalues and unit PC1 directions of two clusters.

    Returns:
        Unit vector of length n.
    """
    c = v_a @ v_b
    gram = np.array([[mu_a, np.sqrt(mu_a * mu_b) * c], [np.sqrt(mu_a * mu_b) * c, mu_b]])
    w = np.linalg.eigh(gram)[1][:, -1]
    v = w[0] * np.sqrt(mu_a) * v_a + w[1] * np.sqrt(mu_b) * v_b
    return v / np.linalg.norm(v)


def latent_component_merges(U, neighbours, taus):
    """Greedy merging of the candidate pair that loses the least first-component homogeneity.

    Each cluster is summarized by its top eigenvalue mu and PC1 direction v; the loss of a merge is
    mu_a + mu_b - rank1_merged (an upper bound on the exact loss). The partition of threshold tau is
    the state at the first time the cheapest candidate loses more than tau.

    Args:
        U: Samples × features unit rank vectors (no constant columns).
        neighbours: Candidate partner set per feature.
        taus: Loss thresholds, one per level.

    Returns:
        labels (features × len(taus)), columns in the order of taus.
    """
    d = U.shape[1]
    members = [np.array([j]) for j in range(d)]
    mu = [1.] * d
    v = [U[:, j] for j in range(d)]
    adjacency = [set(s) for s in neighbours]
    alive = [True] * d
    heap = [(2 - rank1_merged(1., v[a], 1., v[b]), a, b) for a in range(d) for b in adjacency[a] if a < b]
    heapq.heapify(heap)
    labels = np.arange(d)
    pending = sorted(range(len(taus)), key=lambda level: taus[level])
    states = [None] * len(taus)
    while heap and pending:
        loss, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]):
            continue  # one of the two was merged already
        while pending and loss > taus[pending[0]]:
            states[pending.pop(0)] = labels.copy()
        if not pending:
            break
        # The merged cluster k replaces a and b
        k = len(members)
        members.append(np.concatenate([members[a], members[b]]))
        mu.append(mu[a] + mu[b] - loss)
        v.append(rank1_direction(mu[a], v[a], mu[b], v[b]))
        alive[a] = alive[b] = False
        alive.append(True)
        labels[members[k]] = k
        # Its candidates are those of a and b
        partners = (adjacency[a] | adjacency[b]) - {a, b}
        adjacency.append(partners)
        for c in partners:
            adjacency[c] -= {a, b}
            adjacency[c].add(k)
            heapq.heappush(heap, (mu[k] + mu[c] - rank1_merged(mu[k], v[k], mu[c], v[c]), k, c))
    for level in pending:
        states[level] = labels.copy()
    return np.column_stack(states)
