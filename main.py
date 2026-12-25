"""Exact minimum set cover for batches of small instances.

Method, per instance:
  * bitmask representation of every subset;
  * reductions: duplicate/dominated subsets, redundant elements
    (an element whose covering subsets all contain another element),
    and forced subsets covering a unique element;
  * upper bound from rarity-weighted greedy covers;
  * lower bounds from a packing bound and from dual-feasible element
    weights (a fractional packing) found by exponentiated-gradient
    iterations on a penalised dual, polished by dual ascent;
  * iterative-deepening depth-first search over the lowest-degree
    uncovered element, pruned by the size bound, the packing bound,
    the dual-weight bound, and a transposition table of failed
    remainders.
"""
import math
import os
import sys
from math import exp


def solve_one(universe, subsets):
    full0 = (1 << universe) - 1
    union = 0
    for s in subsets:
        union |= s
    if union != full0:
        return -1
    sets = list({s for s in subsets if s})
    base = 0

    # --- reductions, repeated until stable -------------------------------
    while True:
        # Redundant elements: element e is redundant when some other
        # element f is contained in every subset that contains e
        # (dual mask of f is a subset of dual mask of e); covering f
        # then automatically covers e.  Equal dual masks keep one copy.
        dual = [0] * universe
        for j, s in enumerate(sets):
            x = s
            while x:
                b = x & -x
                dual[b.bit_length() - 1] |= 1 << j
                x ^= b
        keep = []
        for e in range(universe):
            de = dual[e]
            redundant = False
            for f in range(universe):
                if f != e:
                    df = dual[f]
                    if df and df | de == de and (df != de or f < e):
                        redundant = True
                        break
            if not redundant:
                keep.append(e)
        changed = False
        if len(keep) < universe:
            pos = {e: i for i, e in enumerate(keep)}
            reduced = []
            for s in sets:
                m = 0
                x = s
                while x:
                    b = x & -x
                    e = b.bit_length() - 1
                    if e in pos:
                        m |= 1 << pos[e]
                    x ^= b
                if m:
                    reduced.append(m)
            sets = list(set(reduced))
            universe = len(keep)
            changed = True
        # Forced subsets: an element in exactly one subset forces it.
        degree = [0] * universe
        for s in sets:
            x = s
            while x:
                b = x & -x
                degree[b.bit_length() - 1] += 1
                x ^= b
        forced = [s for s in sets
                  if any(degree[e] == 1 for e in _bits(s))]
        if forced:
            covered = 0
            for s in forced:
                covered |= s
            base += len(forced)
            rest = []
            for s in sets:
                if s not in forced:
                    m = s & ~covered
                    if m:
                        rest.append(m)
            # Renumber the still-uncovered elements densely.
            remaining = [e for e in range(universe)
                         if not (covered >> e) & 1]
            if not remaining:
                return base
            pos = {e: i for i, e in enumerate(remaining)}
            renumbered = []
            for s in rest:
                m = 0
                x = s
                while x:
                    b = x & -x
                    m |= 1 << pos[b.bit_length() - 1]
                    x ^= b
                renumbered.append(m)
            sets = list(set(renumbered))
            universe = len(remaining)
            changed = True
        if not changed:
            break

    # --- order elements by increasing degree -----------------------------
    # The lowest set bit of a remainder is then a minimum-degree
    # uncovered element: the branching element and the packing choice.
    degree = [0] * universe
    for s in sets:
        x = s
        while x:
            b = x & -x
            degree[b.bit_length() - 1] += 1
            x ^= b
    order = sorted(range(universe), key=lambda e: degree[e])
    pos = [0] * universe
    for i, e in enumerate(order):
        pos[e] = i
    remapped = []
    for s in sets:
        m = 0
        x = s
        while x:
            b = x & -x
            m |= 1 << pos[b.bit_length() - 1]
            x ^= b
        remapped.append(m)
    sets = sorted(set(remapped), key=lambda s: -s.bit_count())
    # Drop dominated subsets (subset of another, strictly smaller).
    kept = []
    for s in sets:
        size = s.bit_count()
        if any(size < k.bit_count() and s | k == k for k in kept):
            continue
        kept.append(s)
    sets = kept
    full = (1 << universe) - 1
    degrees = [degree[e] for e in order]

    elems = []
    by_index = [[] for _ in range(universe)]
    by_element = [[] for _ in range(universe)]
    conflict = [0] * universe
    for j, s in enumerate(sets):
        members = []
        x = s
        while x:
            b = x & -x
            e = b.bit_length() - 1
            members.append(e)
            by_index[e].append(j)
            by_element[e].append(s)
            conflict[e] |= s
            x ^= b
        elems.append(tuple(members))
    by_index = [tuple(v) for v in by_index]

    def greedy(weights):
        rem = full
        count = 0
        while rem:
            best = -1.0
            chosen = 0
            for s, members in zip(sets, elems):
                score = 0.0
                for e in members:
                    if (rem >> e) & 1:
                        score += weights[e]
                if score > best:
                    best = score
                    chosen = s
            rem &= ~chosen
            count += 1
        return count

    upper = min(
        greedy([1.0 / (d * d) if d else 0.0 for d in degrees]),
        greedy([1.0 / d if d else 0.0 for d in degrees]),
    )
    max_size = max(s.bit_count() for s in sets)
    lower = -(-universe // max_size)

    def packing(rem):
        # Elements pairwise never sharing a subset each need their own.
        count = 0
        while rem:
            e = (rem & -rem).bit_length() - 1
            count += 1
            rem &= ~conflict[e]
        return count

    lower = max(lower, packing(full))
    if upper <= lower:
        return base + upper

    # --- dual-feasible weights by exponentiated gradient -----------------
    # Maximise sum(w) subject to every subset's weight sum <= 1; any
    # feasible w lower-bounds the cover size by sum(w) over the
    # uncovered elements.  Penalised objective, multiplicative updates.
    w = [0.18] * universe
    # Two phases: large steps first, then a stiffer penalty with small
    # steps to settle near the fractional-packing optimum.
    for step, rho, rounds in ((0.12, 3.0, 25), (0.04, 8.0, 25)):
        for _ in range(rounds):
            loads = [sum(map(w.__getitem__, members)) for members in elems]
            penalty = [rho * (load - 1.0) if load > 1.0 else 0.0
                       for load in loads]
            get = penalty.__getitem__
            w = [min(1.0, wi * exp(step * (1.0 - sum(map(get, by_index[e]))
                                            - 0.01 * wi)))
                 for e, wi in enumerate(w)]
    loads = [sum(map(w.__getitem__, members)) for members in elems]
    peak = max(loads)
    if peak > 1.0:
        w = [x / peak for x in w]
        loads = [sum(map(w.__getitem__, members)) for members in elems]
    # Dual-ascent polish: raise each weight to its tightest slack.
    slack = [1.0 - load for load in loads]
    for e in range(universe):
        if by_index[e]:
            room = min(slack[j] for j in by_index[e])
            if room > 1e-12:
                w[e] += room
                for j in by_index[e]:
                    slack[j] -= room
    lower = max(lower, math.ceil(sum(w) - 1e-7))
    upper = min(upper, greedy(w))
    if upper <= lower:
        return base + upper
    weight_total = sum(w)

    # --- iterative-deepening search --------------------------------------
    for limit in range(lower, upper):
        failed = {}

        def dfs(rem, left, weight_left):
            if not rem:
                return True
            if left == 0 or weight_left > left + 1e-9:
                return False
            size = rem.bit_count()
            if size > left * max_size:
                return False
            if failed.get(rem, -1) >= left:
                return False
            if packing(rem) > left:
                failed[rem] = left
                return False
            e = (rem & -rem).bit_length() - 1
            if left == 1:
                ok = any(s & rem == rem for s in by_element[e])
                if not ok:
                    failed[rem] = left
                return ok
            # A chosen subset must add at least this many new elements,
            # or the remaining subsets cannot reach the rest.
            need = size - (left - 1) * max_size
            for s in by_element[e]:
                inter = s & rem
                if inter.bit_count() >= need:
                    gained = 0.0
                    y = inter
                    while y:
                        b = y & -y
                        gained += w[b.bit_length() - 1]
                        y ^= b
                    if dfs(rem & ~s, left - 1, weight_left - gained):
                        return True
            if failed.get(rem, -1) < left:
                failed[rem] = left
            return False

        if dfs(full, limit, weight_total):
            return base + limit
    return base + upper


def _bits(mask):
    out = []
    while mask:
        b = mask & -mask
        out.append(b.bit_length() - 1)
        mask ^= b
    return out


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    answers = []
    i = 1
    for _ in range(numbers[0]):
        universe, count = numbers[i], numbers[i + 1]
        i += 2
        subsets = []
        for _ in range(count):
            k = numbers[i]
            i += 1
            mask = 0
            for e in numbers[i:i + k]:
                mask |= 1 << e
            i += k
            subsets.append(mask)
        answers.append(str(solve_one(universe, subsets)))
    return "\n".join(answers) + "\n"


def main():
    names = []
    if os.path.isdir("/input"):
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs("/output", exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join("/output", out_name), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
