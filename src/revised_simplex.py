import time
import numpy as np


def revised_simplex(A, b, c, basis, tol=1e-9, max_iter=100000, time_limit=60, log=True):
    A_red = A[:-1]
    b_red = b[:-1]
    basis = sorted(basis)
    history = []
    status = "iteration limit"
    iterations = 0
    start = time.perf_counter()

    if np.linalg.solve(A_red[:, basis], b_red).min() < -tol:
        raise ValueError("initial basis is not feasible")

    while iterations < max_iter:
        if time.perf_counter() - start > time_limit:
            status = "time limit"
            break

        B = A_red[:, basis]
        x_B = np.linalg.solve(B, b_red)
        y = np.linalg.solve(B.T, c[basis])
        r = c - A_red.T @ y
        r[basis] = 0

        row = {"basis": list(basis), "r": r, "cost": c[basis] @ x_B,
               "entering": None, "leaving": None, "theta": None}

        negative = np.where(r < -tol)[0]
        if len(negative) == 0:
            status = "optimal"
            if log:
                history.append(row)
            break

        enter = int(negative[0])
        direction = np.linalg.solve(B, A_red[:, enter])

        ratios = []
        for p in range(len(basis)):
            if direction[p] > tol:
                ratios.append((max(x_B[p], 0) / direction[p], basis[p]))

        if not ratios:
            status = "unbounded"
            break

        theta = min(t for t, k in ratios)
        leave = min(k for t, k in ratios if t <= theta + tol)

        if log:
            row["entering"] = enter
            row["leaving"] = leave
            row["theta"] = theta
            history.append(row)

        basis.remove(leave)
        basis.append(enter)
        basis.sort()
        iterations += 1

    x = np.zeros(len(c))
    x[basis] = np.linalg.solve(A_red[:, basis], b_red)
    y = np.append(np.linalg.solve(A_red[:, basis].T, c[basis]), 0)

    return {"x": x, "y": y, "cost": c @ x, "basis": basis,
            "iterations": iterations, "status": status, "history": history}