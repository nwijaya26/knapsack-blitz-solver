"""Exact 0/1 knapsack batch solver.

Reads the only file in /input (a batch: T, then per case N W and N
weight/value lines) and writes one maximum-value line per case to
/output/<id>.out.

Method per case, chosen by estimated cost:
- every usable item fits: answer is the sum of values;
- SWAR DP over capacities: the whole DP row is packed into one big
  integer, one lane per capacity, and each item is a shift, an add
  and a lane-wise max done by the bigint unit in C;
- SWAR DP over values: one lane per total value holding the least
  weight achieving it (capped above W), lane-wise min;
- Pareto frontier of (weight, value) pairs, with meet-in-the-middle
  as the fallback when the frontier grows too large (small n, huge
  weights and values).

Lane arithmetic: lanes are B bits wide and every stored lane value
stays below 2**(B-1), so the top bit of each lane is a guard bit.
For lane-wise max(a, b): d = ((a | HI) - b) & HI has the guard bit
set exactly in lanes where a >= b (no borrow can cross a lane,
because a|HI >= 2**(B-1) > b in every lane).  sel = d - (d >> (B-1))
expands that to all low bits set in those lanes, and
b ^ ((a ^ b) & sel) picks a there and b elsewhere.  Lane-wise min
is the same with the operands swapped.  Adding a broadcast constant
v*ONES to a shifted row adds v in every lane with no cross-lane
carry as long as each lane sum stays below 2**B, which the choice
of B guarantees.
"""

import os
from bisect import bisect_right
from itertools import accumulate

# Packed (weight, value) pairs for frontier / meet-in-the-middle:
# value occupies the low 36 bits (n <= 34 items of value <= 1e9 stay
# below 2**36), weight the bits above, so packed addition adds both
# fields at once and sorting packed ints sorts by weight then value.
_SHIFT = 36
_VMASK = (1 << _SHIFT) - 1

# Cache of SWAR lane constants for small rows (many small cases share
# the same (lanes, B)); large rows are built once and not cached.
_const_cache = {}


def _lane_consts(lanes, bits):
    """(ones, hi, full) broadcast constants for `lanes` lanes of
    `bits` bits: ones has a 1 at the bottom of each lane, hi has the
    guard bit of each lane, full masks exactly the packed row."""
    key = (lanes, bits)
    got = _const_cache.get(key)
    if got is None:
        full = (1 << (lanes * bits)) - 1
        ones = full // ((1 << bits) - 1)
        got = (ones, ones << (bits - 1), full)
        if lanes * bits <= 32768:
            _const_cache[key] = got
    return got


def _swar_capacity(items, cap, total_value):
    """DP over capacities: lane c = best value with weight <= c."""
    bits = total_value.bit_length() + 1
    ones, hi, full = _lane_consts(cap + 1, bits)
    dp = 0
    for w, v in items:
        # Add before shifting, so lanes below w stay 0 instead of
        # picking up the broadcast v.
        cand = ((dp + v * ones) << (w * bits)) & full
        d = ((dp | hi) - cand) & hi
        sel = d - (d >> (bits - 1))
        dp = cand ^ ((dp ^ cand) & sel)
    return (dp >> (cap * bits)) & ((1 << bits) - 1)


def _swar_value(items, cap, total_value):
    """DP over values: lane t = least weight achieving value t,
    capped at a sentinel above cap (heavier lanes can never become
    feasible, and capping keeps every lane below the guard bit)."""
    max_w = 0
    for w, _v in items:
        if w > max_w:
            max_w = w
    # Need sentinel = 2**(bits-1) - 1 - max_w > cap, and bits a
    # multiple of 8 so lanes can be read back from the byte string.
    bits = (cap + max_w + 1).bit_length() + 1
    bits = (bits + 7) & ~7
    ones, hi, full = _lane_consts(total_value + 1, bits)
    sentinel = (1 << (bits - 1)) - 1 - max_w
    cap_row = sentinel * ones
    dp = cap_row ^ sentinel  # lane 0 = 0, every other lane sentinel
    low_fill = {}
    for w, v in items:
        # Lanes below v have no predecessor; fill them with the
        # sentinel so the lane-wise min never picks a phantom 0.
        fill = low_fill.get(v)
        if fill is None:
            fill = cap_row & ((1 << (v * bits)) - 1)
            low_fill[v] = fill
        cand = (((dp + w * ones) << (v * bits)) | fill) & full
        d = ((cand | hi) - dp) & hi
        sel = d - (d >> (bits - 1))
        dp = cand ^ ((dp ^ cand) & sel)
        # Cap lanes back to the sentinel so the next add cannot
        # reach the guard bit.
        d = ((cap_row | hi) - dp) & hi
        sel = d - (d >> (bits - 1))
        dp = cap_row ^ ((dp ^ cap_row) & sel)
    # Largest value whose least weight fits: scan lanes from the top.
    raw = dp.to_bytes((total_value + 1) * (bits // 8), "little")
    step = bits // 8
    for t in range(total_value, 0, -1):
        if int.from_bytes(raw[t * step:(t + 1) * step], "little") <= cap:
            return t
    return 0


def _frontier(items, cap, limit=6000):
    """Pareto frontier of packed (weight, value) pairs, weight
    ascending and value strictly increasing.  Returns None if the
    frontier outgrows `limit` (caller falls back to MITM)."""
    fr = [0]
    for w, v in items:
        p = (w << _SHIFT) | v
        shifted = [x + p for x in fr if (x >> _SHIFT) + w <= cap]
        if not shifted:
            continue
        merged = sorted(fr + shifted)
        vals = [x & _VMASK for x in merged]
        prefix_max = list(accumulate(vals, max))
        fr = [x for x, val, prev in zip(merged, vals, [-1] + prefix_max)
              if val > prev]
        if len(fr) > limit:
            return None
    return fr[-1] & _VMASK


def _meet_in_middle(items, cap):
    half = len(items) // 2

    def subsets(part):
        subs = [0]
        for w, v in part:
            p = (w << _SHIFT) | v
            subs += [x + p for x in subs]
        return subs

    right = [x for x in subsets(items[half:]) if (x >> _SHIFT) <= cap]
    right.sort()
    vals = [x & _VMASK for x in right]
    prefix_max = list(accumulate(vals, max))
    keep = [x for x, val, prev in zip(right, vals, [-1] + prefix_max)
            if val > prev]
    weights = [x >> _SHIFT for x in keep]
    values = [x & _VMASK for x in keep]
    best = max(
        (x & _VMASK) + values[bisect_right(weights, cap - (x >> _SHIFT)) - 1]
        for x in subsets(items[:half])
        if (x >> _SHIFT) <= cap
    )
    return best


def _reduce_by_weight(items, cap):
    """For a small capacity and many items: at most cap // w items
    of weight w can be taken, so keep only the most valuable ones
    of each weight.  Exact, and shrinks the DP row updates."""
    buckets = [[] for _ in range(cap + 1)]
    for w, v in items:
        buckets[w].append(v)
    reduced = []
    for w in range(1, cap + 1):
        bucket = buckets[w]
        if bucket:
            bucket.sort(reverse=True)
            reduced.extend((w, v) for v in bucket[:cap // w])
    return reduced


def solve_case(weights, values, cap):
    if cap <= 0 or not weights:
        # Weights are >= 1 per the rules; a zero-weight item would
        # always be taken, so count those defensively.
        return sum(v for w, v in zip(weights, values) if w <= 0)
    if max(weights) <= cap:
        if sum(weights) <= cap:
            return sum(values)
        if min(values) > 0:
            items = list(zip(weights, values))
        else:
            items = [(w, v) for w, v in zip(weights, values) if v > 0]
    else:
        items = [(w, v) for w, v in zip(weights, values)
                 if w <= cap and v > 0]
        if not items:
            return 0
        if sum(w for w, _v in items) <= cap:
            return sum(v for _w, v in items)
    n = len(items)
    total_value = sum(v for _w, v in items)
    if cap <= 4096 and n > 6 * cap + 60:
        items = _reduce_by_weight(items, cap)
        n = len(items)
        total_value = sum(v for _w, v in items)
    # Estimated SWAR work: items x packed-row bits for each DP.
    cap_cost = n * (cap + 1) * (total_value.bit_length() + 1)
    val_cost = n * (total_value + 1) * (cap.bit_length() + 8)
    if n <= 34 and min(cap_cost, val_cost) > 4_000_000:
        answer = _frontier(items, cap)
        if answer is None:
            answer = _meet_in_middle(items, cap)
        return answer
    if cap_cost <= val_cost:
        return _swar_capacity(items, cap, total_value)
    return _swar_value(items, cap, total_value)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    pos = 1
    for _ in range(nums[0]):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        seg = nums[pos:pos + 2 * n]
        pos += 2 * n
        out.append(str(solve_case(seg[0::2], seg[1::2], cap)))
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
