import time
import numpy as np
import pandas as pd
import cvxpy as cp

from src.initial import northwest_corner, least_cost
from src.revised_simplex import revised_simplex
from src.modi import modi
from src.modi_fast import fast_modi


def make_instance(size, seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(0, 21, (size, size))
    C = rng.integers(1, 101, (size, size)).astype(float)
    return C, W.sum(axis=1).astype(float), W.sum(axis=0).astype(float)


def build_A(m, n):
    A = np.zeros((m + n, m * n))
    for i in range(m):
        for j in range(n):
            A[i, i * n + j] = 1
            A[m + j, i * n + j] = 1
    return A


def solve_cvxpy(C, s, d, time_limit):
    t0 = time.perf_counter()
    X = cp.Variable(C.shape, nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(C, X))),
                      [cp.sum(X, axis=1) == s, cp.sum(X, axis=0) == d])
    t1 = time.perf_counter()
    try:
        prob.solve(solver=cp.HIGHS, time_limit=float(time_limit),
                   primal_feasibility_tolerance=1e-9,
                   dual_feasibility_tolerance=1e-9)
        status = prob.status
        iterations = prob.solver_stats.num_iters
    except cp.error.SolverError:
        status, iterations = "failed", None
    t2 = time.perf_counter()

    return {"status": status, "cost": prob.value, "iterations": iterations,
            "X": X.value, "init_time": t1 - t0, "opt_time": t2 - t1}


def solve_own(method, C, s, d, time_limit):
    m, n = C.shape
    algorithm, start = method.split("-")

    t0 = time.perf_counter()
    if start == "NW":
        basis = northwest_corner(s, d)[1]
    else:
        basis = least_cost(C, s, d)[1]
    if algorithm == "RS":
        A = build_A(m, n)
        b = np.concatenate([s, d])
        basis = [i * n + j for i, j in basis]
    t1 = time.perf_counter()

    if algorithm == "RS":
        res = revised_simplex(A, b, C.flatten(), basis, time_limit=time_limit, log=False)
    elif algorithm == "MODI":
        res = modi(C, s, d, basis, time_limit=time_limit, log=False)
    else:
        res = fast_modi(C, s, d, basis, time_limit=time_limit)
    t2 = time.perf_counter()

    return {"status": res["status"], "cost": res["cost"], "iterations": res["iterations"],
            "X": res["x"].reshape(m, n), "init_time": t1 - t0, "opt_time": t2 - t1}


METHODS = ["RS-NW", "MODI-NW", "MODI-LC", "FAST-NW", "FAST-LC"]


def run_benchmark(sizes, seeds, path, time_limit=60):
    solve_cvxpy(*make_instance(3, 0), time_limit)
    rows = []

    for size in sizes:
        for seed in seeds:
            C, s, d = make_instance(size, seed)
            ref = solve_cvxpy(C, s, d, time_limit)

            for method in ["CVXPY"] + METHODS:
                out = ref if method == "CVXPY" else solve_own(method, C, s, d, time_limit)
                X = out.pop("X")
                solved = out["status"] == "optimal"
                rel_error = None
                primal_error = None
                if solved:
                    rel_error = abs(out["cost"] - ref["cost"]) / max(1, abs(ref["cost"]))
                    primal_error = max(np.abs(X.sum(axis=1) - s).max(),
                                       np.abs(X.sum(axis=0) - d).max())

                rows.append({"size": size, "seed": seed, "method": method, **out,
                             "rel_error": rel_error, "primal_error": primal_error})
                print(size, seed, method, out["status"], round(out["opt_time"], 4))

            pd.DataFrame(rows).to_csv(path, index=False)

    return pd.DataFrame(rows)


def summarize(df):
    rows = []
    for (size, method), g in df.groupby(["size", "method"], sort=False):
        q1, q3 = g["opt_time"].quantile([0.25, 0.75])
        rows.append({"size": size, "method": method,
                     "init_median": g["init_time"].median(),
                     "opt_median": g["opt_time"].median(),
                     "opt_iqr": q3 - q1,
                     "iterations": g["iterations"].median(),
                     "max_rel_error": g["rel_error"].max(),
                     "failures": int((g["status"] != "optimal").sum())})
    return pd.DataFrame(rows)