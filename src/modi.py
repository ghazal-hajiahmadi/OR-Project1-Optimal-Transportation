import numpy as np
import time

def build_tree(basis, m, n):
    adj = [[] for _ in range(m + n)]
    for i, j in basis:
        adj[i].append(m + j)
        adj[m + j].append(i)
    return adj


def compute_potentials(C, basis):
    m, n = C.shape
    adj = build_tree(basis, m, n)
    pot = [None] * (m + n)
    pot[0] = 0.0
    stack = [0]

    while stack:
        node = stack.pop()
        for nxt in adj[node]:
            if pot[nxt] is None:
                if node < m:
                    pot[nxt] = C[node, nxt - m] - pot[node]
                else:
                    pot[nxt] = C[nxt, node - m] - pot[node]
                stack.append(nxt)

    if any(p is None for p in pot):
        raise ValueError("basis is not a spanning tree")

    return np.array(pot[:m]), np.array(pot[m:])
def find_cycle(basis, enter, m, n):
    adj = build_tree(basis, m, n)
    start, end = enter[0], m + enter[1]
    parent = {start: None}
    stack = [start]

    while stack:
        node = stack.pop()
        for nxt in adj[node]:
            if nxt not in parent:
                parent[nxt] = node
                stack.append(nxt)

    nodes = [end]
    while nodes[-1] != start:
        nodes.append(parent[nodes[-1]])
    nodes.reverse()

    path = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        path.append((min(a, b), max(a, b) - m))

    return [enter] + path

def compute_flows(basis, s, d):
    m, n = len(s), len(d)
    adj = build_tree(basis, m, n)
    left = np.concatenate([s, d]).astype(float)
    degree = [len(a) for a in adj]
    used = [False] * (m + n)
    leaves = [k for k in range(m + n) if degree[k] == 1]
    X = np.zeros((m, n))

    while leaves:
        node = leaves.pop()
        if degree[node] != 1:
            continue
        other = next(k for k in adj[node] if not used[k])
        i, j = min(node, other), max(node, other) - m
        X[i, j] = left[node]
        left[other] -= left[node]
        used[node] = True
        degree[node] -= 1
        degree[other] -= 1
        if degree[other] == 1:
            leaves.append(other)

    return X


def modi(C, s, d, basis, tol=1e-9, max_iter=100000, time_limit=60, log=True):
    m, n = C.shape
    basis = sorted(basis)
    history = []
    status = "iteration limit"
    iterations = 0
    start = time.perf_counter()

    if len(basis) != m + n - 1:
        raise ValueError("basis must have m+n-1 cells")

    compute_potentials(C, basis)
    X = compute_flows(basis, s, d)

    if X.min() < -tol:
        raise ValueError("initial basis is not feasible")

    while iterations < max_iter:
        if time.perf_counter() - start > time_limit:
            status = "time limit"
            break

        u, v = compute_potentials(C, basis)
        r = C - u[:, None] - v[None, :]
        for i, j in basis:
            r[i, j] = 0

        row = {"basis": list(basis), "r": r, "cost": np.sum(C * X),
               "entering": None, "leaving": None, "theta": None, "cycle": None}

        negative = np.argwhere(r < -tol)
        if len(negative) == 0:
            status = "optimal"
            if log:
                history.append(row)
            break

        enter = (int(negative[0][0]), int(negative[0][1]))
        cycle = find_cycle(basis, enter, m, n)
        minus = cycle[1::2]
        theta = min(X[i, j] for i, j in minus)
        leave = min((i, j) for i, j in minus if X[i, j] <= theta + tol)

        if log:
            row["entering"] = enter
            row["leaving"] = leave
            row["theta"] = theta
            row["cycle"] = cycle
            history.append(row)

        for p, (i, j) in enumerate(cycle):
            X[i, j] += theta if p % 2 == 0 else -theta
        X[leave] = 0

        basis.remove(leave)
        basis.append(enter)
        basis.sort()
        iterations += 1

    u, v = compute_potentials(C, basis)

    return {"x": X.flatten(), "y": np.concatenate([u, v]), "cost": np.sum(C * X),
            "basis": basis, "iterations": iterations, "status": status, "history": history}