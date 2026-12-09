"""Shortest Path Blitz: fastest exact solver.

Reads one case from <input>/<id>.in and writes one answer per query to
<output>/<id>.out. Directories come from MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR (default /input and /output).

Method: one Dijkstra (binary heap, exact Python ints) per distinct query
source, stopping as soon as every target of that source is settled.
Duplicate (source, target) pairs are answered once. Parallel edges, zero
weights, zero cycles and self-loops are handled by plain Dijkstra with
lazy deletion; s == t is 0 and unreachable is -1.
"""

import os

from heapq import heappop, heappush

INF = 1 << 62


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    name = names[0] if names else os.listdir(in_dir)[0]
    in_path = os.path.join(in_dir, name)
    stem = name[:-3] if name.endswith(".in") else name
    out_path = os.path.join(out_dir, stem + ".out")

    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    assert len(nums) == 3 + 3 * m + 2 * q, "malformed input"
    hp_pop, hp_push = heappop, heappush

    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    # Group queries by source, then by target: each (s, t) pair once.
    # s == t is answered 0 immediately and never enters a search.
    ans = [-1] * q
    by_src = {}
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        if s == t:
            ans[qi] = 0
            continue
        targets = by_src.get(s)
        if targets is None:
            by_src[s] = {t: [qi]}
        else:
            idxs = targets.get(t)
            if idxs is None:
                targets[t] = [qi]
            else:
                idxs.append(qi)

    dist = [INF] * n
    touched = []
    for s, targets in by_src.items():
        need = len(targets)
        dist[s] = 0
        touched.append(s)
        heap = [(0, s)]
        while heap:
            d, u = hp_pop(heap)
            if d != dist[u]:
                continue
            idxs = targets.get(u)
            if idxs is not None:
                for qi in idxs:
                    ans[qi] = d
                del targets[u]
                need -= 1
                if need == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    hp_push(heap, (nd, v))
        for node in touched:
            dist[node] = INF
        touched.clear()

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()
