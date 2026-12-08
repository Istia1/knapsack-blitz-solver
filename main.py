"""Exact 0/1 knapsack solver for a batch of cases.

Design (one frontier machine, not a textbook method switch):

Every case is first attacked by *frontier folding*: items are folded
one by one into the Pareto frontier of (weight, value) pairs -- the
set of subset sums no other subset beats on both coordinates.  The
frontier is kept sorted by weight with strictly increasing values,
and each fold step merges the shifted frontier with itself using
sorting and a prefix-maximum prune, both of which run in C speed.

Folding is watched as it runs.  The moment the *observed* frontier
grows past what the remaining work justifies -- either an absolute
cap derived from the case's own numbers, or eight times the frontier
size passing the smaller of the two DP dimensions -- folding stops
and the work is finished by a DP *seeded from the frontier built so
far* (a prefix-maximum seed in weight space, or a minimum-weight seed
in value space, whichever dimension is smaller).  The seed is exact:
every dropped prefix subset is dominated by a frontier pair, so no
optimum is lost.  Cases with at most 30 items instead use split
folding: each half is folded into its own frontier and the two
frontiers are combined with a binary search over prefix maxima.

Items are folded heaviest first, which keeps the frontier small
early and makes the observed-size switch fire sooner.  All-fit
cases answer with the plain sum.  The program is deterministic:
no randomness, no clock, no network, standard library only.

File I/O is mandatory: the batch is read from the single file in
/input (reached through the harness's MAKEFUN_INPUT_DIR stand-in on
the process driver) and answers are written to /output/<id>.out.
"""

import os
from bisect import bisect_right
from itertools import accumulate

INF = 1 << 62


def _fold_step(fr, wi, vi, cap):
    """Fold one item into a Pareto frontier.

    fr: list of (weight, value), weights ascending, values strictly
    increasing.  Returns the frontier of all old subsets plus all
    old subsets extended with this item.
    """
    lim = cap - wi
    cand = [(w + wi, v + vi) for (w, v) in fr if w <= lim]
    if not cand:
        return fr
    # Both halves are sorted, so Timsort merges the two runs in
    # linear time; sorting by (weight, value) puts the best value
    # for each weight last among its duplicates.
    merged = sorted(fr + cand)
    # Dedupe equal weights keeping the largest value; a dict keeps
    # the weight-ascending insertion order.
    ded = dict(merged)
    ws = list(ded)
    vs = list(ded.values())
    pref = list(accumulate(vs, max))
    keep = [i for i, v in enumerate(vs) if v > (pref[i - 1] if i else -1)]
    return [(ws[i], vs[i]) for i in keep]


def _fold(items, cap, limit, switch_dim):
    """Fold items in order, stopping early when the observed frontier
    outgrows the work left.  Returns (frontier, next_index)."""
    fr = [(0, 0)]
    total = len(items)
    for k, (wi, vi) in enumerate(items):
        fr = _fold_step(fr, wi, vi, cap)
        if (
            k >= 31
            and total - k - 1 > 32
            and (
                len(fr) > limit
                or len(fr) * 8 > switch_dim
                # Tiny DP dimensions: a fold step's fixed overhead
                # alone costs more per item than the whole DP update.
                or switch_dim <= 256
            )
        ):
            return fr, k + 1
    return fr, total


def _dp_capacity_seeded(fr, items, cap):
    """Capacity DP seeded from a frontier: dp[j] starts as the best
    frontier value with weight at most j, then the remaining items
    are folded in with the usual DP update."""
    dp = [0] * (cap + 1)
    for w, v in fr:
        if v > dp[w]:
            dp[w] = v
    dp = list(accumulate(dp, max))
    if cap <= 200:
        for wi, vi in items:
            for j in range(cap, wi - 1, -1):
                cand = dp[j - wi] + vi
                if cand > dp[j]:
                    dp[j] = cand
        return dp[cap]
    for wi, vi in items:
        dp[wi:] = list(
            map(max, dp[wi:], [x + vi for x in dp[: cap + 1 - wi]])
        )
    return dp[cap]


def _dp_value_seeded(fr, items, cap, total_value):
    """Value DP seeded from a frontier: dp[v] starts as the minimum
    frontier weight achieving value v, then the remaining items are
    folded in with the usual DP update."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in fr:
        if w < dp[v]:
            dp[v] = w
    for wi, vi in items:
        shifted = [x + wi for x in dp[: total_value + 1 - vi]]
        dp[vi:] = [a if a <= b else b for a, b in zip(dp[vi:], shifted)]
    for v in range(total_value, -1, -1):
        if dp[v] <= cap:
            return v
    return 0


def _fold_rest(fr, items, cap):
    """Keep folding the remaining items onto an existing frontier."""
    for wi, vi in items:
        fr = _fold_step(fr, wi, vi, cap)
    return fr


def _split_fold(items, cap):
    """Fold each half into its own frontier, then combine the two
    frontiers: for each left pair, the best right pair that still
    fits is found by binary search over prefix maxima."""
    half = len(items) // 2
    left, _ = _fold(items[:half], cap, 1 << 20, 1 << 62)
    right, _ = _fold(items[half:], cap, 1 << 20, 1 << 62)
    rw = [w for w, _ in right]
    rv = []
    best = -1
    for _, v in right:
        if v > best:
            best = v
        rv.append(best)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, cap - w) - 1
        if i >= 0:
            total = v + rv[i]
            if total > ans:
                ans = total
    return ans


def _solve_case(items, cap, total_weight, total_value):
    """items: list of (weight, value) already filtered usable, value > 0."""
    if not items or cap <= 0:
        return 0
    if total_weight <= cap:
        return total_value
    # Heaviest first: the frontier stays small early, so the
    # observed-size switch fires sooner on large cases.
    items = sorted(items, reverse=True)
    n = len(items)
    if n <= 30:
        return _split_fold(items, cap)
    limit = max(48, min(cap, total_value) // 10)
    switch_dim = min(cap + 1, total_value + 1)
    fr, nxt = _fold(items, cap, limit, switch_dim)
    if nxt >= n:
        return fr[-1][1]
    rest = items[nxt:]
    cost_cap = len(rest) * (cap + 1)
    cost_val = len(rest) * (total_value + 1)
    if cost_cap <= cost_val:
        if cap <= 4000000:
            return _dp_capacity_seeded(fr, rest, cap)
        # Capacity table out of reach: finish by folding.
        return _fold_rest(fr, rest, cap)[-1][1]
    if total_value <= 4000000:
        return _dp_value_seeded(fr, rest, cap, total_value)
    return _fold_rest(fr, rest, cap)[-1][1]


def solve_bytes(data):
    """Solve a whole batch given as bytes; return the output bytes."""
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(nums):
            break
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        items = []
        total_weight = 0
        total_value = 0
        for _ in range(n):
            if pos + 1 >= len(nums):
                break
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            # Usable items only; value-0 items can never raise the total.
            if w <= cap and v > 0:
                items.append((w, v))
                total_weight += w
                total_value += v
        out.append(str(_solve_case(items, cap, total_weight, total_value)))
    return ("\n".join(out) + "\n").encode() if out else b""


def main():
    # The harness mounts the case input at /input and the answers at
    # /output. On the process driver those mounts reach the program
    # only through their stand-in variables (MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR), which name the mount paths themselves in a
    # container; fall back to the literal paths otherwise.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not os.path.isdir(in_dir):
        in_dir = "input"
    if not os.path.isdir(out_dir):
        out_dir = "output"
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    )
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    result = solve_bytes(data)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
