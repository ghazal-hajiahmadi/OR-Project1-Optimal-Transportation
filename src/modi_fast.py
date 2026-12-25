import time
import numpy as np
from src.modi import build_tree, compute_potentials, compute_flows


def reach(adj, start):
    parent = {start: None}
    stack = [start]
    while stack:
        node = stack.pop()
        for nxt in adj[node]:
            if nxt not in parent:
                parent[nxt] = node
                stack.append(nxt)
    return parent


def fast_modi(C, s, d, basis, list_size=None, max_degenerate=None,
              tol=1e-9, max_iter=100000, time_limit=60):
    m, n = C.shape
    if list_size is None:
        list_size = max(5, int(np.sqrt(m * n)))
    if max_degenerate is None:
        max_degenerate = m + n

    basis = set(basis)
    if len(basis) != m + n - 1:
        raise ValueError("basis must have m+n-1 cells")

    u, v = compute_potentials(C, list(basis))
    X = compute_flows(list(basis), s, d)
    if X.min() < -tol:
        raise ValueError("initial basis is not feasible")

    adj = build_tree(basis, m, n)
    cand = np.empty(0, dtype=int)
    status = "iteration limit"
    iterations = 0
    full_scans = 0
    bland_pivots = 0
    degenerate_run = 0
    start = time.perf_counter()

    while iterations < max_iter:
        if time.perf_counter() - start > time_limit:
            status = "time limit"
            break

        use_bland = degenerate_run >= max_degenerate
        k = None

        if not use_bland and len(cand) > 0:
            ci, cj = np.divmod(cand, n)
            rc = C[ci, cj] - u[ci] - v[cj]
            cand = cand[rc < -tol]
            rc = rc[rc < -tol]
            if len(cand) > 0:
                k = cand[np.argmin(rc)]

        if k is None:
            r = (C - u[:, None] - v[None, :]).ravel()
            full_scans += 1
            negative = np.flatnonzero(r < -tol)
            if len(negative) == 0:
                status = "optimal"
                break
            if use_bland:
                k = negative[0]
                cand = np.empty(0, dtype=int)
            else:
                if len(negative) > list_size:
                    negative = negative[np.argpartition(r[negative], list_size)[:list_size]]
                cand = negative
                k = cand[np.argmin(r[cand])]

        if use_bland:
            bland_pivots += 1

        i, j = divmod(int(k), n)
        reduced = C[i, j] - u[i] - v[j]

        parent = reach(adj, i)
        nodes = [m + j]
        while nodes[-1] != i:
            nodes.append(parent[nodes[-1]])
        nodes.reverse()
        cycle = [(i, j)] + [(min(a, b), max(a, b) - m) for a, b in zip(nodes[:-1], nodes[1:])]

        minus = cycle[1::2]
        theta = min(X[p, q] for p, q in minus)
        leave = min((p, q) for p, q in minus if X[p, q] <= theta + tol)

        for t, (p, q) in enumerate(cycle):
            X[p, q] += theta if t % 2 == 0 else -theta
        X[leave] = 0

        a, b = leave[0], m + leave[1]
        adj[a].remove(b)
        adj[b].remove(a)

        side = reach(adj, i)
        sign = 1
        if 0 in side:
            side = reach(adj, m + j)
            sign = -1
        for node in side:
            if node < m:
                u[node] += sign * reduced
            else:
                v[node - m] -= sign * reduced

        adj[i].append(m + j)
        adj[m + j].append(i)
        basis.remove(leave)
        basis.add((i, j))

        degenerate_run = degenerate_run + 1 if theta <= tol else 0
        iterations += 1

    return {"x": X.flatten(), "y": np.concatenate([u, v]), "cost": np.sum(C * X),
            "basis": sorted(basis), "iterations": iterations, "status": status,
            "full_scans": full_scans, "bland_pivots": bland_pivots}