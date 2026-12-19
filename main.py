import os


class _Abort(Exception):
    pass


def _solve_subset_sum(ws, W, tot_w):
    from math import gcd

    g = gcd(*ws)
    if g > 1:
        ws = [w // g for w in ws]
        W //= g
        tot_w //= g
    if W <= 250000:
        mask = (1 << (W + 1)) - 1
        dp = 1
        for w in ws:
            dp = (dp | (dp << w)) & mask
            if dp >> W:
                return W * g
        return (dp.bit_length() - 1) * g
    from _bisect import bisect_right

    use_float = tot_w < (1 << 53)
    if use_float:
        arr = [float(w) for w in ws]
        Wf = float(W)
        zero = 0.0
    else:
        arr = ws
        Wf = W
        zero = 0

    arr.sort(reverse=True)
    n = len(arr)
    mid = n >> 1

    def build(half):
        s = [zero]
        for w in half:
            lim = Wf - w
            if lim < zero:
                continue
            if s[-1] <= lim:
                s += list(map(w.__add__, s))
            else:
                idx = bisect_right(s, lim)
                if idx == 0:
                    continue
                s += map(w.__add__, s[:idx])
            s.sort()
        return s

    L = build(arr[:mid])
    R = build(arr[mid:])

    next_r = iter(reversed(R)).__next__
    rj = next_r()
    gap = Wf
    for lim in map(Wf.__sub__, L):
        while rj > lim:
            rj = next_r()
        d = lim - rj
        if d < gap:
            gap = d
            if gap == zero:
                break
    return int(Wf - gap) * g


def _solve_bitmask_delta_dp(ws, ds, W, g):
    mask = (1 << (W + 1)) - 1
    dp0 = 1
    items = []
    for w, d in zip(ws, ds):
        if d == 0:
            dp0 = (dp0 | (dp0 << w)) & mask
        else:
            items.append((d, w))
    dp = [0] * (sum(ds) + 1)
    dp[0] = dp0
    items.sort()
    cur = 0
    for d, w in items:
        for k in range(cur, -1, -1):
            x = dp[k]
            if x:
                dp[k + d] = (dp[k + d] | (x << w)) & mask
        cur += d
    return max((x.bit_length() - 1) * g + k for k, x in enumerate(dp) if x)


def _solve_bitmask_card_dp(ws, W, C, g):
    mask = (1 << (W + 1)) - 1
    dp = [0] * (len(ws) + 1)
    dp[0] = 1
    cur = 0
    for w in ws:
        for k in range(cur, -1, -1):
            x = dp[k]
            if x:
                dp[k + 1] = (dp[k + 1] | (x << w)) & mask
        cur += 1
    return max((x.bit_length() - 1) * g + k * C for k, x in enumerate(dp) if x)


def _solve_mitm_tight_delta(items, W, best, D_sum):
    from _bisect import bisect_right
    from operator import sub, mul, floordiv, gt
    from itertools import accumulate, chain, compress, repeat

    shift = (D_sum + 1).bit_length()
    mask = (1 << shift) - 1
    Bf = float(1 << shift)
    modf = Bf
    W_lim = float((W << shift) + D_sum)

    def values(s):
        # packed x = w * modf + d, value = w + d = x - w * (modf - 1)
        return list(map(sub, s,
                        map(mul, map(floordiv, s, repeat(modf)),
                            repeat(modf - 1.0))))

    def prune(s):
        vs = values(s)
        return list(compress(s, map(gt, vs, chain((-1.0,), accumulate(vs, max)))))

    ordered = sorted(items, key=lambda it: it[0], reverse=True)
    built = []
    for idx, half in enumerate((ordered[0::2], ordered[1::2])):
        s = [0.0]
        prev_len = 1
        for w, v in half:
            x = float((w << shift) + (v - w))
            s += list(map(x.__add__, s))
            s.sort()
            del s[bisect_right(s, W_lim):]
            if len(s) >= 32768 and len(s) >= prev_len * 2:
                s = prune(s)
                prev_len = len(s)
        if idx == 1 and len(s) > 1:
            D_R = sum(v - w for w, v in half)
            if min(map(sub, s[1:], s[:-1])) < float((D_R + 1) << shift):
                s = prune(s)
        built.append(s)
    L, R = built
    thresh = float(best - D_sum) * Bf
    next_r = iter(reversed(R)).__next__
    rj = next_r()
    for xl in L:
        lim = W_lim - xl
        while rj > lim:
            rj = next_r()
        s = xl + rj
        if s > thresh:
            si = int(s)
            cand = (si >> shift) + (si & mask)
            if cand > best:
                best = cand
                thresh = float(best - D_sum) * Bf
    return best


def _solve_mitm_general(items, W, tot_v, best):
    from _bisect import bisect_left
    from operator import gt
    from itertools import accumulate, chain, compress

    shift = (tot_v + 1).bit_length()
    mask = (1 << shift) - 1
    W_packed = (W + 1) << shift

    def prune(s):
        vs = list(map(mask.__and__, s))
        return list(compress(s, map(gt, vs, chain((-1,), accumulate(vs, max)))))

    def build_pareto(half, need_final):
        s = [0]
        prev_len = 1
        for w, v in half:
            x = (w << shift) + v
            s += list(map(x.__add__, s))
            s.sort()
            del s[bisect_left(s, W_packed):]
            if len(s) >= 16384 and len(s) >= prev_len * 2:
                s = prune(s)
                prev_len = len(s)
        if need_final:
            s = prune(s)
        return s

    L = build_pareto(items[0::2], False)
    R = build_pareto(items[1::2], True)
    next_r = iter(reversed(R)).__next__
    rj = next_r()
    W_top = W_packed - 1
    for x in L:
        lim = W_top - x
        while rj > lim:
            rj = next_r()
        cand = (x + rj) & mask
        if cand > best:
            best = cand
    return best


def solve_instance(n, W, ws_raw, vs_raw):
    filt = [(w, v) for w, v in zip(ws_raw, vs_raw) if w <= W]
    if not filt:
        return 0
    ws = [w for w, v in filt]
    vs = [v for w, v in filt]
    tot_w = sum(ws)
    tot_v = sum(vs)
    if tot_w <= W:
        return tot_v
    m = len(filt)
    if m == 1:
        return vs[0]
    min_w = min(ws)
    max_w = max(ws)
    ds = [v - w for w, v in filt]
    min_d = min(ds)
    max_d = max(ds)
    if min_w == max_w:
        vs.sort(reverse=True)
        return sum(vs[:W // min_w])
    if min_d == 0 and max_d == 0:
        return _solve_subset_sum(ws, W, tot_w)

    from math import gcd

    g = gcd(*ws)
    Wg = W // g
    if Wg <= 600 and m * Wg <= 24000:
        dp = [0] * (Wg + 1)
        for w, v in filt:
            wg = w // g
            dp[wg:] = map(max, dp[wg:], map(v.__add__, dp[:-wg]))
        return dp[Wg]
    D = tot_v - tot_w
    if min_d >= 0 and D <= 72 and Wg * (D + 1) <= 2500000:
        return _solve_bitmask_delta_dp([w // g for w in ws], ds, Wg, g)
    if min_d == max_d and Wg * m <= 2500000:
        return _solve_bitmask_card_dp([w // g for w in ws], Wg, min_d, g)

    if g > 1:
        items = [(w // g, v) for w, v in filt]
        cap = Wg
    else:
        items = filt
        cap = W
    items.sort(key=lambda it: it[1] / it[0], reverse=True)
    for i in range(1, m):
        wi, vi = items[i]
        j = i - 1
        while j >= 0 and items[j][1] * wi < vi * items[j][0]:
            items[j + 1] = items[j]
            j -= 1
        items[j + 1] = (wi, vi)
    w0, v0 = items[0]
    wl, vl = items[-1]
    if v0 * wl == vl * w0:
        best_w = _solve_subset_sum([w for w, v in items], cap,
                                   sum(w for w, v in items))
        return (best_w * v0) // w0

    pref_w = 0
    pref_v = 0
    b = m
    for i, (w, v) in enumerate(items):
        if pref_w + w > cap:
            b = i
            break
        pref_w += w
        pref_v += v
    wb, vb = items[b]
    c = cap - pref_w

    best = pref_v
    cap_left = c
    for w, v in items[b + 1:]:
        if w <= cap_left:
            cap_left -= w
            best += v
    mv = max(vs)
    if mv > best:
        best = mv
    if b >= 1:
        wprev, vprev = items[b - 1]
        val = pref_v - vprev + vb
        cap_left = cap - (pref_w - wprev + wb)
        if cap_left >= 0:
            for w, v in items[b + 1:]:
                if w <= cap_left:
                    cap_left -= w
                    val += v
            if val > best:
                best = val
    if pref_v + (c * vb) // wb <= best:
        return best

    lp_num = pref_v * wb + c * vb
    best_num = best * wb
    base = 0
    rem_W = cap
    remaining = []
    for i, (w, v) in enumerate(items):
        if i < b:
            if lp_num - (v * wb - w * vb) <= best_num:
                base += v
                rem_W -= w
            else:
                remaining.append((w, v))
        elif i > b:
            if lp_num - (w * vb - v * wb) > best_num:
                remaining.append((w, v))
        else:
            remaining.append((w, v))
    if rem_W < 0:
        return best
    remaining = [it for it in remaining if it[0] <= rem_W]
    if not remaining:
        return best if best >= base else base
    tot_w_r = sum(w for w, v in remaining)
    tot_v_r = sum(v for w, v in remaining)
    if tot_w_r <= rem_W:
        cand = base + tot_v_r
        return best if best >= cand else cand
    m2 = len(remaining)

    best_rem = best - base
    min_w2 = min(w for w, v in remaining)
    max_w2 = max(w for w, v in remaining)
    fw0, fv0 = remaining[0]
    fwl, fvl = remaining[-1]
    if min_w2 * 10 >= max_w2 * 8 and fv0 * fwl * 100 <= fvl * fw0 * 105 and m2 <= 32:
        budget = 64
    elif m2 >= 26:
        budget = 12000
    else:
        budget = 5000

    ws = [w for w, _ in remaining]
    vs = [v for _, v in remaining]
    rem_w = [0] * (m2 + 1)
    rem_v = [0] * (m2 + 1)
    min_w_arr = [rem_W + 1] * (m2 + 1)
    rw = 0
    rv = 0
    mw = rem_W + 1
    for i in range(m2 - 1, -1, -1):
        wi = ws[i]
        rw += wi
        rv += vs[i]
        if wi < mw:
            mw = wi
        rem_w[i] = rw
        rem_v[i] = rv
        min_w_arr[i] = mw

    nodes = 0

    def dfs(idx, cap, val):
        nonlocal best_rem, nodes
        if cap < min_w_arr[idx]:
            if val > best_rem:
                best_rem = val
            return
        while ws[idx] > cap:
            idx += 1
        nodes += 1
        if nodes > budget:
            raise _Abort
        if rem_w[idx] <= cap:
            tot = val + rem_v[idx]
            if tot > best_rem:
                best_rem = tot
            return
        c = cap
        v = val
        i = idx
        while ws[i] <= c:
            c -= ws[i]
            v += vs[i]
            i += 1
        if v > best_rem:
            best_rem = v
        if c == 0:
            return
        ub = v + (c * vs[i]) // ws[i]
        if ub <= best_rem:
            return
        if c >= min_w_arr[i + 1]:
            dfs(i + 1, c, v)
            if ub <= best_rem:
                return
        k = i - 1
        while k >= idx:
            c += ws[k]
            v -= vs[k]
            if v + rem_v[k + 1] > best_rem:
                dfs(k + 1, c, v)
                if ub <= best_rem:
                    return
            k -= 1

    try:
        dfs(0, rem_W, 0)
        cand = base + best_rem
        return best if best >= cand else cand
    except _Abort:
        pass

    if g == 1:
        ds2 = [v - w for w, v in remaining]
        min_d2 = min(ds2)
        D_sum = sum(ds2)
        if (min_d2 >= 0 and D_sum <= 256
                and ((rem_W + 1) << ((D_sum + 1).bit_length())) < (1 << 53)):
            cand = base + _solve_mitm_tight_delta(remaining, rem_W,
                                                  best - base, D_sum)
            return best if best >= cand else cand
    cand = base + _solve_mitm_general(remaining, rem_W, tot_v_r, best - base)
    return best if best >= cand else cand


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    fname = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            fname = name
            break
    if fname is None:
        return
    nums = list(map(int, open(in_dir + "/" + fname, "rb").read().split()))
    if not nums:
        return
    pos = 1
    out = []
    append = out.append
    for _ in range(nums[0]):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        end = pos + 2 * n
        append(str(solve_instance(n, W, nums[pos:end:2], nums[pos + 1:end:2])))
        pos = end
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + "/" + fname[:-3] + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
