"""E7: Ward on squared correlations vs ClustOfVar-like variants, on the features of one bacterium (prototype).

Variants (spec in the session plan file and the research log, E7):
    W       Ward on sqrt(2 (1 - rho^2)), cut at heights calibrated on pairs of features
    C0      exact ClustOfVar greedy agglomeration (brute force; small sets only)
    CA      the W tree, cut by ClustOfVar homogeneity loss
    CB      scaled ClustOfVar: candidates = 10 nearest neighbours, clusters summarized by PC1
    CB_all  CB with every pair as a candidate (isolates the PC1-summary approximation)
Homogeneity H(A) = mu_1(A), the top eigenvalue of the members' correlation matrix; the merge
loss is H(A) + H(B) - H(A u B). Levels: two single features merge iff |rho| >= r, r in LEVELS.
"""
from pathlib import Path
import heapq
import sys
import time
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score

PROJECT = Path("/home/kapachy/Microbium/tensor_feature_selection")
sys.path.insert(0, str(PROJECT))
from datasets.loading import load
from evaluation.clustering import fidelity, inflation, redundancy_reduction
from experiments import cache
from experiments.clustering_exploration import EXPERIMENT, PROCEDURES
from experiments.runner import output_folder
from methods.clustering.aggregation import mean, medoid, standardized_ranks
from methods.preprocessing import prevalence_filter

OUT = output_folder("ward_variants")
LEVELS = (.5, .7, .9)  # |rho| at which two single features merge
SEEDS = range(42, 47)
N_NEIGHBOURS = 10
JITTER = .05
SCENARIOS = {"S1 base": dict(r=.7), "S2 sign flips": dict(r=.7, flip=.3),
             "S3 nested": dict(r=.7, nested=True), "S4 null": dict(r=0.)}
REAL_SIZES = (300, 500, 1000)
VARIANTS = ("W", "CA", "CB", "CB_all")


# ---------- Data ----------

def simulate_set(seed, r, flip=0., nested=False, n=150, n_blocks=50, mean_block_size=8, prevalence=(.1, .9)):
    """One synthetic 'bacterium': sparse abundances with known blocks (notebook 01 generator, extended).

    Args:
        seed: Random seed.
        r: Share of a member's latent variance from its block latent.
        flip: Share of features whose latent is negated (anti-correlated with their block).
        nested: If True, groups of 2-3 blocks share a presence factor (half the block latent) and a prevalence.
        n, n_blocks, mean_block_size: Samples, blocks, mean block size (geometric sizes).
        prevalence: (low, high) range of the detection rate.

    Returns:
        X (samples × features CSR), block per feature, group per feature (= block unless nested).
    """
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n_blocks), rng.geometric(1 / mean_block_size, n_blocks))
    d = len(blocks)
    block_latent = rng.standard_normal((n, n_blocks))
    group_of_block = np.arange(n_blocks)
    if nested:
        # Consecutive blocks form groups of 2-3 that share a presence factor
        group_of_block = np.repeat(np.arange(n_blocks), rng.integers(2, 4, n_blocks))[:n_blocks]
        shared = rng.standard_normal((n, n_blocks))[:, group_of_block]
        block_latent = np.sqrt(.5) * shared + np.sqrt(.5) * block_latent
    groups = group_of_block[blocks]
    latent = np.sqrt(r) * block_latent[:, blocks] + np.sqrt(1 - r) * rng.standard_normal((n, d))
    latent *= np.where(rng.random(d) < flip, -1, 1)
    # Members of a group share a prevalence; detected above the feature's (1 - prevalence) quantile
    feature_prevalence = np.clip(rng.uniform(*prevalence, n_blocks)[groups] + rng.uniform(-JITTER, JITTER, d), .05, 1)
    position = np.floor((1 - feature_prevalence) * (n - 1)).astype(int)
    cutoff = np.sort(latent, axis=0)[position, np.arange(d)]
    X = np.where(latent > cutoff, np.exp(latent), 0.)
    keep = (X > 0).sum(axis=0) >= 5  # the prevalence filter of the pipeline (5 samples)
    return sparse.csr_matrix(X[:, keep]), blocks[keep], groups[keep]


def unit_ranks(X):
    """Standardized ranks scaled to unit columns, so U'U is the Spearman correlation matrix.

    Args:
        X: Samples × features matrix (no constant columns).

    Returns:
        U (samples × features).
    """
    return standardized_ranks(X.toarray()) / np.sqrt(X.shape[0])


# ---------- Homogeneity ----------

def homogeneity(U, members, C=None):
    """Top eigenvalue of the members' correlation matrix, through the smaller of the two Gram matrices.

    Args:
        U: Unit rank vectors (samples × features).
        members: Feature indices.
        C: Optional precomputed feature correlation matrix (small sets).

    Returns:
        mu_1.
    """
    if len(members) == 1:
        return 1.
    if C is not None and len(members) <= U.shape[0]:
        return np.linalg.eigvalsh(C[np.ix_(members, members)])[-1]
    block = U[:, members]
    gram = block.T @ block if len(members) <= U.shape[0] else block @ block.T
    return np.linalg.eigvalsh(gram)[-1]


def top_component(U, members):
    """Top eigenvalue and unit PC1 direction (in sample space) of the members.

    Args:
        U: Unit rank vectors.
        members: Feature indices.

    Returns:
        mu_1, v (unit vector of length n).
    """
    block = U[:, members]
    if len(members) <= U.shape[0]:
        values, vectors = np.linalg.eigh(block.T @ block)
        v = block @ vectors[:, -1]
    else:
        values, vectors = np.linalg.eigh(block @ block.T)
        v = vectors[:, -1]
    return values[-1], v / np.linalg.norm(v)


def rank1_merged(mu_a, v_a, mu_b, v_b):
    """Top eigenvalue of mu_a v_a v_a' + mu_b v_b v_b' (never above the exact merged eigenvalue).

    Args:
        mu_a, v_a, mu_b, v_b: Eigenvalues and unit PC1 directions of the two clusters.

    Returns:
        Merged eigenvalue estimate.
    """
    c2 = (v_a @ v_b) ** 2
    return (mu_a + mu_b) / 2 + np.sqrt((mu_a - mu_b) ** 2 / 4 + mu_a * mu_b * c2)


def rank1_direction(mu_a, v_a, mu_b, v_b):
    """Unit top eigenvector of mu_a v_a v_a' + mu_b v_b v_b'.

    Args:
        mu_a, v_a, mu_b, v_b: Eigenvalues and unit PC1 directions of the two clusters.

    Returns:
        Unit vector of length n.
    """
    c = v_a @ v_b
    gram = np.array([[mu_a, np.sqrt(mu_a * mu_b) * c], [np.sqrt(mu_a * mu_b) * c, mu_b]])
    w = np.linalg.eigh(gram)[1][:, -1]
    v = w[0] * np.sqrt(mu_a) * v_a + w[1] * np.sqrt(mu_b) * v_b
    return v / np.linalg.norm(v)


# ---------- W and CA ----------

def ward_tree(U, block=2000):
    """Ward tree on distances sqrt(2 (1 - rho^2)), the Euclidean distances between the u u' maps.

    Args:
        U: Unit rank vectors (samples × features).
        block: Rows of correlations computed at once.

    Returns:
        scipy linkage matrix.
    """
    d = U.shape[1]
    condensed = np.empty(d * (d - 1) // 2)
    position = 0
    for start in range(0, d, block):
        rho = U[:, start:start + block].T @ U[:, start:]
        for i in range(rho.shape[0]):
            row = rho[i, i + 1:]
            condensed[position:position + len(row)] = np.sqrt(np.clip(2 * (1 - row ** 2), 0, None))
            position += len(row)
    return linkage(condensed, "ward")


def ward_cut(tree, r):
    """Cut where two single features merge iff |rho| >= r.

    Args:
        tree: Ward linkage matrix.
        r: Level.

    Returns:
        Labels.
    """
    return fcluster(tree, t=np.sqrt(2 * (1 - r ** 2)), criterion="distance")


def node_losses(tree, U, tau_max=np.inf):
    """ClustOfVar loss of every Ward merge whose two children pass at tau_max (others: inf).

    Args:
        tree: Ward linkage matrix.
        U: Unit rank vectors.
        tau_max: Largest threshold that will be used.

    Returns:
        Loss per node (leaves first, then merges).
    """
    d = len(tree) + 1
    mu, loss = np.ones(2 * d - 1), np.full(2 * d - 1, np.inf)
    passes = np.zeros(2 * d - 1, bool)
    passes[:d] = True
    members = {}
    for i, (a, b, _, _) in enumerate(tree):
        a, b, node = int(a), int(b), d + i
        if not (passes[a] and passes[b]):
            continue
        union = np.concatenate([members.pop(a, [a]), members.pop(b, [b])]).astype(int)
        mu[node] = homogeneity(U, union)
        loss[node] = mu[a] + mu[b] - mu[node]
        passes[node] = loss[node] <= tau_max
        if passes[node]:
            members[node] = union
    return loss


def ca_cut(tree, loss, tau):
    """Maximal subtrees of the Ward tree whose every merge loses at most tau.

    Args:
        tree: Ward linkage matrix.
        loss: Loss per node (node_losses).
        tau: Threshold.

    Returns:
        Labels.
    """
    d = len(tree) + 1
    parent = np.arange(d)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    valid = np.zeros(2 * d - 1, bool)
    valid[:d] = True
    leaf = np.concatenate([np.arange(d), np.zeros(d - 1, int)])
    for i, (a, b, _, _) in enumerate(tree):
        a, b, node = int(a), int(b), d + i
        leaf[node] = leaf[a]
        valid[node] = valid[a] and valid[b] and loss[node] <= tau
        if valid[node]:
            parent[find(leaf[a])] = find(leaf[b])
    return np.array([find(x) for x in range(d)])


def ca_cut_to(tree, loss, m):
    """CA cut whose number of clusters is closest to m (bisection on tau).

    Args:
        tree, loss: As in ca_cut.
        m: Target number of clusters.

    Returns:
        Labels.
    """
    low, high = 0., float(loss[np.isfinite(loss)].max(initial=0)) + 1
    best = ca_cut(tree, loss, low)
    for _ in range(40):
        middle = (low + high) / 2
        labels = ca_cut(tree, loss, middle)
        if abs(len(np.unique(labels)) - m) < abs(len(np.unique(best)) - m):
            best = labels
        if len(np.unique(labels)) > m:
            low = middle
        else:
            high = middle
    return best


# ---------- C0 and CB ----------

def clv_exact(U, taus):
    """Exact ClustOfVar greedy agglomeration over all pairs (brute force).

    The partition of threshold tau is the state at the first time the cheapest merge loses more than tau.

    Args:
        U: Unit rank vectors (small number of features).
        taus: Thresholds.

    Returns:
        Dict tau -> labels.
    """
    d = U.shape[1]
    C = U.T @ U
    loss = 1 - np.abs(C)
    np.fill_diagonal(loss, np.inf)
    members = {j: np.array([j]) for j in range(d)}
    mu = np.ones(d)
    labels = np.arange(d)
    pending, recorded = sorted(taus), {}
    while pending:
        a, b = divmod(int(np.argmin(loss)), d)
        best = loss[a, b]
        while pending and not best <= pending[0]:
            recorded[pending.pop(0)] = labels.copy()
        if not pending:
            break
        # Merge b into a; the merged cluster keeps slot a
        members[a] = np.concatenate([members[a], members.pop(b)])
        labels[members[a]] = a
        mu[a] = mu[a] + mu[b] - best
        loss[b, :] = loss[:, b] = np.inf
        for c in members:
            if c != a:
                loss[a, c] = loss[c, a] = mu[a] + mu[c] - homogeneity(U, np.concatenate([members[a], members[c]]), C)
    return recorded


def nearest_neighbours(U, k=N_NEIGHBOURS, block=2000):
    """The k features with the largest rho^2 to each feature, symmetrized.

    Args:
        U: Unit rank vectors.
        k: Neighbours per feature.
        block: Rows of correlations computed at once.

    Returns:
        List of neighbour sets.
    """
    d = U.shape[1]
    neighbours = [set() for _ in range(d)]
    for start in range(0, d, block):
        rho2 = (U[:, start:start + block].T @ U) ** 2
        rho2[np.arange(rho2.shape[0]), np.arange(start, start + rho2.shape[0])] = -1
        top = np.argpartition(-rho2, min(k, d - 1) - 1, axis=1)[:, :k]
        for i, row in enumerate(top):
            for j in row:
                neighbours[start + i].add(int(j))
                neighbours[int(j)].add(start + i)
    return neighbours


def clv_greedy(U, neighbours, taus, targets=(), exact=False):
    """ClustOfVar greedy agglomeration restricted to candidate pairs, with PC1 cluster summaries.

    The merge loss uses the rank-1 estimate of the merged eigenvalue (an upper bound on the
    exact loss), or the exact eigenvalue if exact=True.

    Args:
        U: Unit rank vectors.
        neighbours: Candidate partner set per feature.
        taus: Thresholds (states at the first time the cheapest candidate loses more than tau).
        targets: Numbers of clusters at which to record the state (merging past the thresholds).
        exact: Use exact merged eigenvalues (for verification).

    Returns:
        Dict tau -> labels, dict target m -> labels.
    """
    d = U.shape[1]
    members = [np.array([j]) for j in range(d)]
    mu = [1.] * d
    v = [U[:, j] / np.linalg.norm(U[:, j]) for j in range(d)]
    adjacency = [set(s) for s in neighbours]
    alive = [True] * d

    def merged(a, b):
        if exact:
            return homogeneity(U, np.concatenate([members[a], members[b]]))
        return rank1_merged(mu[a], v[a], mu[b], v[b])

    heap = [(mu[a] + mu[b] - merged(a, b), a, b) for a in range(d) for b in adjacency[a] if a < b]
    heapq.heapify(heap)
    labels = np.arange(d)
    m = d
    pending_tau, pending_m = sorted(taus), sorted(set(targets), reverse=True)
    by_tau, by_m = {}, {}
    while pending_m and pending_m[0] >= m:
        by_m[pending_m.pop(0)] = labels.copy()
    while heap and (pending_tau or pending_m):
        best, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]):
            continue
        while pending_tau and best > pending_tau[0]:
            by_tau[pending_tau.pop(0)] = labels.copy()
        if not (pending_tau or pending_m):
            break
        # New cluster k replaces a and b
        k = len(members)
        members.append(np.concatenate([members[a], members[b]]))
        if exact:
            mu_k, v_k = top_component(U, members[k])
        else:
            mu_k, v_k = mu[a] + mu[b] - best, rank1_direction(mu[a], v[a], mu[b], v[b])
        mu.append(mu_k)
        v.append(v_k)
        alive[a] = alive[b] = False
        alive.append(True)
        labels[members[k]] = k
        m -= 1
        while pending_m and pending_m[0] >= m:
            by_m[pending_m.pop(0)] = labels.copy()
        partners = (adjacency[a] | adjacency[b]) - {a, b}
        adjacency.append(partners)
        for c in partners:
            adjacency[c] -= {a, b}
            adjacency[c].add(k)
            heapq.heappush(heap, (mu[k] + mu[c] - merged(k, c), k, c))
    for tau in pending_tau:
        by_tau[tau] = labels.copy()
    for target in pending_m:
        by_m[target] = labels.copy()
    return by_tau, by_m


# ---------- Metrics and comparison ----------

def partition_metrics(X, raw_ranks, raw_lambda, labels):
    """Size, redundancy reduction and fidelity of one partition (mean and medoid aggregation).

    Args:
        X: Samples × features matrix of the set.
        raw_ranks: Standardized ranks of the features.
        raw_lambda: λ of the features.
        labels: Cluster label per feature.

    Returns:
        Dict of metrics.
    """
    n, d = X.shape
    m = len(np.unique(labels))
    row = dict(m=m, compression=m / d)
    for name, aggregation in (("mean", mean), ("medoid", medoid)):
        Z, ids = aggregation(X, labels, np.arange(n))
        ranks = standardized_ranks(Z.toarray())
        varies = ranks.any(axis=0)
        cluster_lambda = inflation(ranks[:, varies])
        row[f"lambda_{name}"] = cluster_lambda
        row[f"rr_{name}"] = redundancy_reduction(cluster_lambda, raw_lambda)
        row[f"fidelity_{name}"] = fidelity(raw_ranks, labels, ranks[:, varies], ids[varies])
    return row


def compare_set(X, info, truth=None, groups=None, context=None):
    """All variants on one feature set, at the calibrated levels and at C0's number of clusters.

    Args:
        X: Samples × features matrix (one bacterium or one synthetic set).
        info: Dict of identifying columns (set, seed, ...).
        truth: True block per feature (synthetic), or None.
        groups: True group per feature (nested scenario), or None.
        context: Dict name -> labels of reference partitions (calibrated comparison only).

    Returns:
        List of row dicts, dict of runtimes.
    """
    U = unit_ranks(X)
    raw_ranks = standardized_ranks(X.toarray())
    raw_lambda = inflation(raw_ranks)
    taus = [1 - r for r in LEVELS]
    seconds = {}

    start = time.time()
    c0 = clv_exact(U, taus)
    seconds["C0"] = time.time() - start
    start = time.time()
    tree = ward_tree(U)
    w = {r: ward_cut(tree, r) for r in LEVELS}
    seconds["W"] = time.time() - start
    start = time.time()
    loss = node_losses(tree, U)
    ca = {r: ca_cut(tree, loss, 1 - r) for r in LEVELS}
    seconds["CA"] = time.time() - start + seconds["W"]
    targets = [len(np.unique(c0[1 - r])) for r in LEVELS]
    start = time.time()
    cb_tau, cb_m = clv_greedy(U, nearest_neighbours(U), taus, targets)
    seconds["CB"] = time.time() - start
    every = [set(range(X.shape[1])) - {j} for j in range(X.shape[1])]
    start = time.time()
    cball_tau, cball_m = clv_greedy(U, every, taus, targets)
    seconds["CB_all"] = time.time() - start

    partitions = []
    for r, target in zip(LEVELS, targets):
        partitions += [("C0", r, "calibrated", c0[1 - r]), ("W", r, "calibrated", w[r]),
                       ("CA", r, "calibrated", ca[r]), ("CB", r, "calibrated", cb_tau[1 - r]),
                       ("CB_all", r, "calibrated", cball_tau[1 - r]),
                       ("W", r, "matched", fcluster(tree, target, criterion="maxclust")),
                       ("CA", r, "matched", ca_cut_to(tree, loss, target)),
                       ("CB", r, "matched", cb_m[target]), ("CB_all", r, "matched", cball_m[target])]
        if truth is not None:
            partitions.append(("truth", r, "calibrated", truth))
        for name, labels in (context or {}).items():
            partitions.append((name, r, "calibrated", labels))

    rows = []
    for variant, r, comparison, labels in partitions:
        row = dict(info, variant=variant, level=r, comparison=comparison, d=X.shape[1],
                   target_m=targets[LEVELS.index(r)], ari_c0=adjusted_rand_score(c0[1 - r], labels),
                   **partition_metrics(X, raw_ranks, raw_lambda, labels))
        if truth is not None:
            row["ari_truth"] = adjusted_rand_score(truth, labels)
        if groups is not None:
            row["ari_groups"] = adjusted_rand_score(groups, labels)
        rows.append(row)
    return rows, seconds


# ---------- Checks (before any run) ----------

def checks():
    """Correctness checks of the spec; raises AssertionError on failure."""
    rng = np.random.default_rng(0)
    X, _, _ = simulate_set(1, r=.7, n_blocks=5)
    U = unit_ranks(X[:, :30])
    taus = [1 - r for r in LEVELS]
    # 1. CB with every pair and exact eigenvalues reproduces C0
    every = [set(range(U.shape[1])) - {j} for j in range(U.shape[1])]
    exact_cb = clv_greedy(U, every, taus, exact=True)[0]
    c0 = clv_exact(U, taus)
    for tau in taus:
        assert adjusted_rand_score(c0[tau], exact_cb[tau]) == 1, f"CB exact != C0 at tau {tau}"
    assert len(np.unique(c0[1 - .7])) < U.shape[1] - 5, "toy too easy: C0 merged almost nothing"
    # 2. The rank-1 merged eigenvalue never exceeds the exact one
    for _ in range(500):
        size = rng.integers(2, 20)
        a, b = np.split(rng.permutation(U.shape[1])[:size], [rng.integers(1, size)])
        mu_a, v_a = top_component(U, a)
        mu_b, v_b = top_component(U, b)
        assert rank1_merged(mu_a, v_a, mu_b, v_b) <= homogeneity(U, np.concatenate([a, b])) + 1e-9
    # 3. Ward cut calibration: pairs at |rho| 0.71 (and -0.71) merge at the 0.7 level, 0.69 does not
    # Orthonormal, centered basis: QR of centered columns keeps them centered
    raw = rng.standard_normal((50, 4))
    basis = np.linalg.qr(raw - raw.mean(axis=0))[0]
    for rho, together in ((.71, True), (-.71, True), (.69, False)):
        second = rho * basis[:, 0] + np.sqrt(1 - rho ** 2) * basis[:, 1]
        U_pair = np.column_stack([basis[:, 0], second, basis[:, 2], basis[:, 3]])
        rho_actual = U_pair[:, 0] @ U_pair[:, 1]
        labels = ward_cut(ward_tree(U_pair), .7)
        assert (labels[0] == labels[1]) == (abs(rho_actual) >= .7), f"Ward calibration at rho {rho_actual:.3f}"
        assert (labels[0] == labels[1]) == together
    # 4. Sign invariance: negating features leaves every partition unchanged
    X, _, _ = simulate_set(2, r=.7, n_blocks=8)
    U = unit_ranks(X)
    flipped = U * np.where(rng.random(U.shape[1]) < .3, -1, 1)
    for name, run in (("W", lambda V: {t: ward_cut(ward_tree(V), 1 - t) for t in taus}),
                      ("C0", lambda V: clv_exact(V, taus)),
                      ("CA", lambda V: {t: ca_cut(ward_tree(V), node_losses(ward_tree(V), V), t) for t in taus}),
                      ("CB", lambda V: clv_greedy(V, nearest_neighbours(V), taus)[0])):
        original, negated = run(U), run(flipped)
        for tau in taus:
            assert adjusted_rand_score(original[tau], negated[tau]) == 1, f"{name} not sign-invariant"
    print("checks passed", flush=True)


# ---------- Runs ----------

def synthetic_rows():
    """All variants on the four synthetic scenarios × seeds."""
    rows, times = [], []
    for scenario, settings in SCENARIOS.items():
        for seed in SEEDS:
            X, blocks, groups = simulate_set(seed, **settings)
            result, seconds = compare_set(X, dict(set=scenario, seed=seed), truth=blocks,
                                          groups=groups if settings.get("nested") else None)
            rows += result
            times += [dict(set=scenario, seed=seed, d=X.shape[1], variant=k, seconds=s) for k, s in seconds.items()]
            print(f"{scenario} seed {seed}: d={X.shape[1]}, C0 {seconds['C0']:.1f} s", flush=True)
    return rows, times


def real_rows():
    """All variants on three JoS_2022 bacteria of about 300, 500 and 1,000 features."""
    data = load("JoS_2022")
    kept = prevalence_filter(data.X, EXPERIMENT.prevalence, EXPERIMENT.min_samples)
    X_all = data.X[:, kept].tocsc()
    bacterium = data.feature_axes[kept][:, 0]
    sizes = np.bincount(bacterium)
    directory = cache.clustering_folder("JoS_2022", "full", np.arange(X_all.shape[0]),
                                        PROCEDURES["Bernoulli-join - bacteria"], EXPERIMENT.prevalence_settings)
    join_labels = cache.load_labels(directory, kept)[0][:, 0]
    rng = np.random.default_rng(42)
    rows, times, negative = [], [], []
    for target in REAL_SIZES:
        candidates = np.flatnonzero((sizes >= .8 * target) & (sizes <= 1.2 * target))
        chosen = int(rng.choice(candidates))
        members = np.flatnonzero(bacterium == chosen)
        X = X_all[:, members].tocsr()
        # Share of negative correlations among strongly correlated pairs
        U = unit_ranks(X)
        rho = (U.T @ U)[np.triu_indices(len(members), k=1)]
        negative.append(dict(set=f"JoS_2022 bacterium {chosen}", d=len(members),
                             strong_pairs=int(np.sum(np.abs(rho) >= .5)),
                             negative_share=float(np.mean(rho[np.abs(rho) >= .5] < 0))))
        result, seconds = compare_set(X, dict(set=f"real ~{target}", seed=chosen),
                                      context={"Bernoulli-join - bacteria": join_labels[members]})
        rows += result
        times += [dict(set=f"real ~{target}", seed=chosen, d=len(members), variant=k, seconds=s)
                  for k, s in seconds.items()]
        print(f"real ~{target}: bacterium {chosen}, d={len(members)}, C0 {seconds['C0']:.1f} s", flush=True)
    largest = np.flatnonzero(bacterium == sizes.argmax())
    return rows, times, negative, X_all, largest


def scaling_rows(X_all, largest):
    """Runtime and peak memory of W, CA and CB on slices of the largest JoS_2022 bacterium."""
    rows = []
    for d in (1000, 5000, 20000):
        U = unit_ranks(X_all[:, largest[:d]].tocsr())
        runs = {"W": lambda: [ward_cut(ward_tree(U), r) for r in LEVELS],
                "CA": lambda: node_losses(ward_tree(U), U, tau_max=1 - LEVELS[0]),
                "CB": lambda: clv_greedy(U, nearest_neighbours(U), [1 - r for r in LEVELS])}
        for name, run in runs.items():
            start = time.time()
            run()
            seconds = time.time() - start
            tracemalloc.start()
            run()
            peak = tracemalloc.get_traced_memory()[1] / 1e9
            tracemalloc.stop()
            rows.append(dict(set="JoS_2022 largest bacterium slice", d=d, variant=name, seconds=seconds, peak_gb=peak))
            print(f"scaling d={d} {name}: {seconds:.1f} s, peak {peak:.2f} GB", flush=True)
    return rows


# ---------- Figures ----------

def plot_ari(table, comparison, path):
    """Heatmap of the mean ARI with C0, one panel per set, variants × levels."""
    sets = list(dict.fromkeys(table.set))
    part = table[table.comparison.eq(comparison) & table.variant.isin(VARIANTS)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.2 * len(sets), 3.6), squeeze=False)
    for ax, name in zip(axes.flat, sets):
        grid = part[part.set.eq(name)].groupby(["variant", "level"]).ari_c0.mean().unstack().reindex(VARIANTS)
        image = ax.imshow(grid.values, vmin=0, vmax=1, cmap="viridis")
        for (i, j), value in np.ndenumerate(grid.values):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value < .6 else "black", fontsize=8)
        ax.set(title=name, xticks=range(len(LEVELS)), xticklabels=[f"|ρ|={r}" for r in LEVELS],
               yticks=range(len(VARIANTS)), yticklabels=VARIANTS, xlabel="Level", ylabel="Variant")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.8, label="ARI with exact ClustOfVar (C0)")
    fig.suptitle(f"Agreement with exact ClustOfVar ({comparison} comparison; mean over seeds)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(table, path):
    """Fidelity against redundancy reduction (mean aggregation), calibrated levels, one panel per set."""
    sets = list(dict.fromkeys(table.set))
    part = table[table.comparison.eq("calibrated")]
    variants = list(dict.fromkeys(part.variant))
    colors = {v: plt.get_cmap("tab10")(i) for i, v in enumerate(variants)}
    markers = dict(zip(LEVELS, ("o", "s", "^")))
    fig, axes = plt.subplots(1, len(sets), figsize=(4 * len(sets), 4), squeeze=False)
    for ax, name in zip(axes.flat, sets):
        means = part[part.set.eq(name)].groupby(["variant", "level"])[["fidelity_mean", "rr_mean"]].mean()
        for (variant, level), row in means.iterrows():
            ax.scatter(row.fidelity_mean, row.rr_mean, color=colors[variant], marker=markers[level], s=40, alpha=.8)
        ax.set(title=name, xlabel="Fidelity (mean aggregation)", ylabel="Redundancy reduction (mean aggregation)")
        ax.grid(alpha=.3)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=v) for v, c in colors.items()]
    handles += [plt.Line2D([], [], color="gray", marker=m, linestyle="", label=f"|ρ| = {r}") for r, m in markers.items()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1, .5))
    fig.suptitle("Fidelity vs redundancy reduction at the calibrated levels (mean over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(times, scaling, path):
    """Runtime against the number of features, per variant (log-log)."""
    combined = pd.concat([times, scaling])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for variant, part in combined.groupby("variant"):
        means = part.groupby("d").seconds.mean()
        ax.plot(means.index, means.values, marker="o", label=variant)
    ax.set(xscale="log", yscale="log", xlabel="Number of features d", ylabel="Runtime (s)",
           title="Runtime of the variants (synthetic, real bacteria, largest-bacterium slices)")
    ax.grid(alpha=.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    """Checks, then the synthetic, real and scaling runs; writes tables and figures."""
    start = time.time()
    checks()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    rows, times = synthetic_rows()
    real, real_times, negative, X_all, largest = real_rows()
    table = pd.DataFrame(rows + real)
    table.to_csv(OUT / "tables/variants.csv", index=False)
    pd.DataFrame(negative).to_csv(OUT / "tables/negative_correlations.csv", index=False)
    print(pd.DataFrame(negative).to_string(index=False), flush=True)
    times = pd.DataFrame(times + real_times)
    scaling = pd.DataFrame(scaling_rows(X_all, largest))
    pd.concat([times, scaling]).to_csv(OUT / "tables/runtime.csv", index=False)
    plot_ari(table, "calibrated", OUT / "figures/ari_calibrated.png")
    plot_ari(table, "matched", OUT / "figures/ari_matched.png")
    plot_tradeoff(table, OUT / "figures/fidelity_vs_rr.png")
    plot_runtime(times, scaling, OUT / "figures/runtime.png")
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["checks"]:
        checks()
    else:
        main()
