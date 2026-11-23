"""Exact graph of strong phi correlations between binary detection patterns.

Each feature is reduced to its detection pattern (value > 0) over the training
samples. Two features with supports r, s and co-detection count c have

    phi = (n c - r s) / sqrt(r s (n - r)(n - s)),

and are joined by an edge when |phi| >= threshold. A full p × p comparison is
impossible (p ~ 1e6), so the search is exact but pruned:

1. Minor states: a feature detected in more than half the samples is replaced by
   its complement. This flips the sign of phi for pairs with one flipped feature
   and keeps every minor support <= n/2.
2. Groups: features with identical minor states are merged; members of one group
   have |phi| = 1 with each other.
3. Support bins: for supports r, s, |phi| >= t is only feasible if a closed-form
   bound allows it; infeasible bin pairs are skipped entirely.
4. Positive phi: phi >= t needs an overlap c >= bound(r, s). With samples ordered
   rare-first, two sets with that overlap must share a token in their prefixes
   (PPJoin prefix filter), so only prefix-sharing pairs are checked exactly.
5. Negative phi: needs c <= bound(r, s); feasible only for supports near n/2, so
   the few feasible bin pairs are checked exhaustively.
Every candidate is verified with an exact popcount overlap.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations_with_replacement
import math

import numpy as np
from numba import njit
from scipy import sparse

EPSILON = 1e-12


def phi_edges(X_train, threshold, workers=4):
    """Find all feature pairs with |phi| >= threshold on training detections.

    Args:
        X_train: Training samples × features matrix; detection means value > 0.
        threshold: Minimum absolute phi of an edge.
        workers: Threads over support-bin pairs.

    Returns:
        i, j: int32 column positions with i < j, sorted by (i, j).
        phi: float32 signed phi of each edge.
    """
    n = X_train.shape[0]
    bits, support = pack_detections(X_train)
    flipped = support > n // 2
    group_bits, members, offsets, group_support = minor_state_groups(bits, support, flipped, n)
    tokens, token_offsets = rare_first_tokens(X_train, members, flipped, group_bits, group_support, n)
    search = dict(n=n, threshold=threshold, bits=group_bits, tokens=tokens, token_offsets=token_offsets,
                  bins={int(r): np.flatnonzero(group_support == r) for r in np.unique(group_support)})
    relations = search_group_pairs(search, group_support, workers)
    return feature_edges(relations, offsets, members, flipped)


def pack_detections(X_train):
    """Pack each feature's detections into uint64 words (bit k = sample k).

    Args:
        X_train: Training samples × features matrix.

    Returns:
        bits: features × ceil(n / 64) uint64 array, support: detections per feature.
    """
    X = sparse.csc_matrix(X_train)
    n, n_features = X.shape
    words = (n + 63) // 64
    bits = np.zeros((n_features, words), dtype=np.uint64)
    for start in range(0, n_features, 10_000):
        stop = min(n_features, start + 10_000)
        detected = X[:, start:stop].toarray().T > 0
        packed = np.packbits(detected, axis=1, bitorder="little")
        padded = np.zeros((stop - start, words * 8), dtype=np.uint8)
        padded[:, :packed.shape[1]] = packed
        bits[start:stop] = padded.view(np.uint64)
    support = np.asarray((X > 0).sum(axis=0)).ravel()
    return bits, support


def minor_state_groups(bits, support, flipped, n):
    """Complement the flipped features and group identical patterns of the non-constant features.

    Args:
        bits: Packed detections (modified in place for flipped features).
        support: Detections per feature.
        flipped: Features detected in more than half the samples.
        n: Number of training samples.

    Returns:
        group_bits: Packed minor state of each group.
        members: Feature positions, ordered by group.
        offsets: Group g holds members[offsets[g]:offsets[g + 1]].
        group_support: Minor support (<= n/2) of each group.
    """
    # Complement flipped features, clearing the padding bits of the last word
    bits[flipped] = ~bits[flipped]
    if n % 64:
        bits[flipped, -1] &= np.uint64((1 << (n % 64)) - 1)
    minor_support = np.minimum(support, n - support)

    # Group identical minor states; features detected in no or all samples have no edges
    active = np.flatnonzero((support >= 1) & (support < n))
    group_bits, group = np.unique(bits[active], axis=0, return_inverse=True)
    group = group.ravel()
    members = active[np.argsort(group, kind="stable")]
    offsets = np.r_[0, np.cumsum(np.bincount(group, minlength=len(group_bits)))]
    return group_bits, members, offsets, minor_support[members[offsets[:-1]]]


def rare_first_tokens(X_train, features, flipped, group_bits, group_support, n):
    """List each group's samples in one global order, rarest samples first (ties by sample index).

    Args:
        X_train: Training samples × features matrix.
        features: The grouped (non-constant) features.
        flipped: Features detected in more than half the samples.
        group_bits, group_support: Packed minor state and its support per group.
        n: Number of training samples.

    Returns:
        tokens: Sample ranks of every group, concatenated (uint16).
        token_offsets: Start of each group's tokens.
    """
    # How often each sample appears in the minor states of all grouped features
    detected = sparse.csc_matrix(X_train > 0, dtype=np.int64)
    plain, complement = features[~flipped[features]], features[flipped[features]]
    frequency = (np.asarray(detected[:, plain].sum(axis=1)).ravel()
                 + len(complement) - np.asarray(detected[:, complement].sum(axis=1)).ravel())
    rank_of_sample = np.empty(n, dtype=np.int64)
    rank_of_sample[np.lexsort((np.arange(n), frequency))] = np.arange(n)

    # Ranks of each group's samples, in increasing order
    tokens = np.empty(int(group_support.sum()), dtype=np.uint16)
    token_offsets = np.r_[0, np.cumsum(group_support)].astype(np.int64)
    for start in range(0, len(group_bits), 50_000):
        stop = min(len(group_bits), start + 50_000)
        present = np.unpackbits(group_bits[start:stop].view(np.uint8), axis=1, bitorder="little")[:, :n]
        by_rank = np.zeros_like(present)
        by_rank[:, rank_of_sample] = present
        tokens[token_offsets[start]:token_offsets[stop]] = np.nonzero(by_rank)[1]
    return tokens, token_offsets


def search_group_pairs(search, group_support, workers):
    """Run the exact search over every feasible pair of support bins.

    Args:
        search: Dict with n, threshold, bits, tokens, token_offsets and bins (support -> groups).
        group_support: Minor support per group.
        workers: Threads over bin pairs.

    Returns:
        List of (left groups, right groups, phi) arrays, one per bin pair.
    """
    n, threshold = search["n"], search["threshold"]
    bin_pairs = list(combinations_with_replacement(sorted(search["bins"]), 2))
    jobs = [partial(positive_pairs, search, r, s) for r, s in bin_pairs if positive_feasible(n, r, s, threshold)]
    # Negative phi <= -t is impossible unless some support is close enough to n/2
    rho = group_support.max() / n if len(group_support) else 0.
    if rho > 0 and threshold <= rho / (1 - rho) + EPSILON:
        jobs += [partial(negative_pairs, search, r, s) for r, s in bin_pairs if negative_feasible(n, r, s, threshold)]
    if not jobs:
        return []
    # Run one job alone first so the numba kernels compile before the threads start
    relations = [jobs[0]()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        relations += list(pool.map(lambda job: job(), jobs[1:]))
    return relations


def positive_bound(n, r, s, threshold):
    """Smallest integer overlap that can give phi >= threshold.

    Args:
        n: Number of samples.
        r, s: Supports of the two detection patterns.
        threshold: Phi threshold.

    Returns:
        Required overlap (conservative by EPSILON).
    """
    value = (r * s + threshold * math.sqrt(r * s * (n - r) * (n - s))) / n
    return int(math.ceil(value - EPSILON * max(1.0, abs(value))))


def negative_bound(n, r, s, threshold):
    """Largest integer overlap that can give phi <= -threshold.

    Args:
        n: Number of samples.
        r, s: Supports of the two detection patterns.
        threshold: Phi threshold.

    Returns:
        Maximum allowed overlap (conservative by EPSILON).
    """
    value = (r * s - threshold * math.sqrt(r * s * (n - r) * (n - s))) / n
    return int(math.floor(value + EPSILON * max(1.0, abs(value))))


def positive_feasible(n, r, s, threshold):
    """Whether two minor states can reach phi >= threshold.

    Args:
        n: Number of samples.
        r, s: Supports of the two detection patterns.
        threshold: Phi threshold.

    Returns:
        True if the bin pair must be searched.
    """
    small, large = min(r, s), max(r, s)
    max_phi = math.sqrt(small * (n - large) / (large * (n - small)))
    return max_phi >= threshold - EPSILON and positive_bound(n, r, s, threshold) <= small


def negative_feasible(n, r, s, threshold):
    """Whether two minor states can reach phi <= -threshold.

    Args:
        n: Number of samples.
        r, s: Supports of the two detection patterns.
        threshold: Phi threshold.

    Returns:
        True if the bin pair must be searched.
    """
    max_abs_phi = math.sqrt(r * s / ((n - r) * (n - s)))
    return max_abs_phi >= threshold - EPSILON and negative_bound(n, r, s, threshold) >= 0


def exact_phi(n, r, s, overlap):
    """Phi of detection patterns from their supports and overlaps.

    Args:
        n: Number of samples.
        r, s: Supports of the two patterns.
        overlap: Co-detection counts (array).

    Returns:
        Phi per overlap (float64).
    """
    return (n * overlap.astype(np.float64) - r * s) / math.sqrt(float(r) * s * (n - r) * (n - s))


def positive_pairs(search, r, s):
    """Group pairs from bins r <= s with phi >= threshold (PPJoin).

    Args:
        search: See search_group_pairs.
        r, s: Minor supports of the two bins.

    Returns:
        left groups, right groups, phi.
    """
    n, threshold = search["n"], search["threshold"]
    required = positive_bound(n, r, s, threshold)
    r_groups, s_groups = search["bins"][r], search["bins"][s]
    r_prefix, s_prefix = r - required + 1, s - required + 1
    # Index the side with fewer prefix tokens, query with the other
    if len(r_groups) * r_prefix <= len(s_groups) * s_prefix:
        index, query = (r_groups, r, r_prefix), (s_groups, s, s_prefix)
    else:
        index, query = (s_groups, s, s_prefix), (r_groups, r, r_prefix)
    left, right, overlap = _positive_candidates(
        *query, *index, required, r == s, search["tokens"], search["token_offsets"], search["bits"], n)
    # Exact phi check (the overlap bound is conservative)
    phi = exact_phi(n, query[1], index[1], overlap)
    keep = phi + EPSILON >= threshold
    return left[keep], right[keep], phi[keep]


def negative_pairs(search, r, s):
    """Group pairs from bins r <= s with phi <= -threshold (exhaustive within the bin pair).

    Args:
        search: See search_group_pairs.
        r, s: Minor supports of the two bins.

    Returns:
        left groups, right groups, phi.
    """
    n, threshold = search["n"], search["threshold"]
    left, right, overlap = _negative_candidates(search["bins"][r], search["bins"][s],
                                                negative_bound(n, r, s, threshold), r == s, search["bits"])
    phi = exact_phi(n, r, s, overlap)
    keep = phi - EPSILON <= -threshold
    return left[keep], right[keep], phi[keep]


def feature_edges(relations, offsets, members, flipped):
    """Turn group relations and duplicate groups into sorted, signed feature pairs (12 bytes per edge).

    Args:
        relations: (left groups, right groups, minor-state phi) per bin pair.
        offsets, members: Group membership (see minor_state_groups).
        flipped: Features whose minor state is their complement.

    Returns:
        i, j (int32, i < j, sorted by (i, j)), phi (float32, signed).
    """
    parts = [oriented_edges(*expand_relations(left, right, phi, offsets, members), flipped)
             for left, right, phi in relations if len(left)]
    parts.append(oriented_edges(*group_cliques(offsets, members), flipped))
    i, j, phi = (np.concatenate([part[k] for part in parts]) for k in range(3))
    del parts
    order = np.argsort((i.astype(np.uint64) << np.uint64(32)) | j.astype(np.uint64))
    return i[order], j[order], phi[order]


def expand_relations(left, right, phi, offsets, members):
    """All member pairs of related groups (Cartesian product of the two groups).

    Args:
        left, right: Related groups.
        phi: Phi of each group pair.
        offsets, members: Group membership.

    Returns:
        first, second (feature positions), phi of each feature pair.
    """
    left_sizes, right_sizes = np.diff(offsets)[left], np.diff(offsets)[right]
    pair_counts = left_sizes * right_sizes
    relation = np.repeat(np.arange(len(left)), pair_counts)
    position = np.arange(len(relation)) - np.repeat(np.cumsum(pair_counts) - pair_counts, pair_counts)
    first = members[offsets[left[relation]] + position // right_sizes[relation]]
    second = members[offsets[right[relation]] + position % right_sizes[relation]]
    return first, second, phi[relation]


def group_cliques(offsets, members):
    """All member pairs inside each group of identical minor states (phi = 1 before sign).

    Args:
        offsets, members: Group membership.

    Returns:
        first, second (feature positions), phi (ones).
    """
    first, second = [], []
    for group in np.flatnonzero(np.diff(offsets) > 1):
        group_members = members[offsets[group]:offsets[group + 1]]
        upper_first, upper_second = np.triu_indices(len(group_members), k=1)
        first.append(group_members[upper_first])
        second.append(group_members[upper_second])
    first = np.concatenate(first) if first else np.array([], dtype=np.int64)
    second = np.concatenate(second) if second else np.array([], dtype=np.int64)
    return first, second, np.ones(len(first))


def oriented_edges(first, second, phi, flipped):
    """Restore phi signs (one flipped endpoint negates phi) and orient pairs as i < j.

    Args:
        first, second: Feature positions of each pair.
        phi: Minor-state phi of each pair.
        flipped: Features whose minor state is their complement.

    Returns:
        i, j (int32), phi (float32).
    """
    sign = np.where(flipped[first] == flipped[second], 1., -1.)
    i, j = np.minimum(first, second).astype(np.int32), np.maximum(first, second).astype(np.int32)
    return i, j, (phi * sign).astype(np.float32)


# ---------------------------------------------------------------- compiled kernels

@njit(cache=True, nogil=True)
def _popcount(x):
    """Number of set bits in a uint64 word (SWAR bit counting).

    Args:
        x: uint64 word.

    Returns:
        Bit count.
    """
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, nogil=True)
def _overlap(left, right):
    """Size of the intersection of two packed bit rows.

    Args:
        left, right: uint64 words of the same length.

    Returns:
        Number of shared set bits.
    """
    total = 0
    for word in range(left.shape[0]):
        total += _popcount(left[word] & right[word])
    return total


@njit(cache=True, nogil=True)
def _grow(array):
    """Grow an output buffer.

    Args:
        array: Full buffer.

    Returns:
        Copy with doubled capacity (new half uninitialized).
    """
    larger = np.empty(2 * len(array), dtype=array.dtype)
    larger[:len(array)] = array
    return larger


@njit(cache=True, nogil=True)
def _positive_candidates(query_groups, query_support, query_prefix, index_groups, index_support,
                         index_prefix, required, self_join, tokens, token_offsets, bits, n_tokens):
    """PPJoin: pairs sharing a prefix token, passing the positional bound and the exact overlap.

    Args:
        query_groups, query_support, query_prefix: Query bin's groups, support and prefix length.
        index_groups, index_support, index_prefix: Indexed bin's groups, support and prefix length.
        required: Minimum overlap.
        self_join: True if both bins are the same (each unordered pair once).
        tokens, token_offsets: Rare-first sample ranks of every group.
        bits: Packed minor state of every group.
        n_tokens: Number of samples.

    Returns:
        query groups, index groups, overlaps of the pairs reaching the required overlap.
    """
    # Inverted index from each token to (index group, position) over index prefixes
    starts = np.zeros(n_tokens + 1, dtype=np.int64)
    for local in range(len(index_groups)):
        offset = token_offsets[index_groups[local]]
        for position in range(index_prefix):
            starts[tokens[offset + position] + 1] += 1
    starts = np.cumsum(starts)
    posting_group = np.empty(starts[-1], dtype=np.int64)
    posting_position = np.empty(starts[-1], dtype=np.int64)
    cursor = starts[:-1].copy()
    for local in range(len(index_groups)):
        offset = token_offsets[index_groups[local]]
        for position in range(index_prefix):
            token = tokens[offset + position]
            posting_group[cursor[token]] = local
            posting_position[cursor[token]] = position
            cursor[token] += 1

    seen = np.full(len(index_groups), -1, dtype=np.int64)
    touched = np.empty(len(index_groups), dtype=np.int64)
    out_left = np.empty(1024, dtype=np.int64)
    out_right = np.empty(1024, dtype=np.int64)
    out_overlap = np.empty(1024, dtype=np.int64)
    count = 0
    for query_number in range(len(query_groups)):
        query = query_groups[query_number]
        offset = token_offsets[query]
        n_touched = 0
        # Collect candidates sharing a prefix token, skipping those that cannot reach the overlap
        for query_position in range(query_prefix):
            token = tokens[offset + query_position]
            for place in range(starts[token], starts[token + 1]):
                local = posting_group[place]
                if self_join and index_groups[local] >= query:
                    continue
                if seen[local] == query_number:
                    continue
                remaining = 1 + min(query_support - query_position - 1, index_support - posting_position[place] - 1)
                if remaining < required:
                    continue
                seen[local] = query_number
                touched[n_touched] = local
                n_touched += 1
        # Verify candidates with the exact overlap
        for item in range(n_touched):
            group = index_groups[touched[item]]
            overlap = _overlap(bits[query], bits[group])
            if overlap >= required:
                if count == len(out_left):
                    out_left, out_right, out_overlap = _grow(out_left), _grow(out_right), _grow(out_overlap)
                out_left[count], out_right[count], out_overlap[count] = query, group, overlap
                count += 1
    return out_left[:count], out_right[:count], out_overlap[:count]


@njit(cache=True, nogil=True)
def _negative_candidates(left_groups, right_groups, max_overlap, self_join, bits):
    """All group pairs across two bins whose exact overlap is at most max_overlap.

    Args:
        left_groups, right_groups: Groups of the two bins.
        max_overlap: Largest allowed overlap.
        self_join: True if both bins are the same (each unordered pair once).
        bits: Packed minor state of every group.

    Returns:
        left groups, right groups, overlaps of the passing pairs.
    """
    out_left = np.empty(1024, dtype=np.int64)
    out_right = np.empty(1024, dtype=np.int64)
    out_overlap = np.empty(1024, dtype=np.int64)
    count = 0
    for left in left_groups:
        for right in right_groups:
            if self_join and right >= left:
                continue
            overlap = _overlap(bits[left], bits[right])
            if overlap <= max_overlap:
                if count == len(out_left):
                    out_left, out_right, out_overlap = _grow(out_left), _grow(out_right), _grow(out_overlap)
                out_left[count], out_right[count], out_overlap[count] = left, right, overlap
                count += 1
    return out_left[:count], out_right[:count], out_overlap[:count]
