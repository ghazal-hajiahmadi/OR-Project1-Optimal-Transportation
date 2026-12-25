import numpy as np


def northwest_corner(s, d, verbose=False):
    m, n = len(s), len(d)
    s_left = s.astype(float)
    d_left = d.astype(float)
    X = np.zeros((m, n))
    basis = []
    i, j = 0, 0

    while len(basis) < m + n - 1:
        q = min(s_left[i], d_left[j])
        X[i, j] = q
        basis.append((i, j))
        s_left[i] -= q
        d_left[j] -= q
        if verbose:
            print(f"cell ({i+1},{j+1}) gets {q:g}   supply left: {s_left}   demand left: {d_left}")
        if s_left[i] <= 1e-9 and i < m - 1:
            i += 1
        else:
            j += 1

    return X, basis


def least_cost(C, s, d, verbose=False):
    m, n = C.shape
    s_left = s.astype(float)
    d_left = d.astype(float)
    X = np.zeros((m, n))
    basis = []
    row_open = [True] * m
    col_open = [True] * n

    for k in np.argsort(C, axis=None, kind="stable"):
        i, j = divmod(int(k), n)
        if not (row_open[i] and col_open[j]):
            continue
        q = min(s_left[i], d_left[j])
        X[i, j] = q
        basis.append((i, j))
        s_left[i] -= q
        d_left[j] -= q
        if verbose:
            print(f"cell ({i+1},{j+1}) cost {C[i, j]:g} gets {q:g}")
        if len(basis) == m + n - 1:
            break
        if s_left[i] <= 1e-9 and sum(row_open) > 1:
            row_open[i] = False
        else:
            col_open[j] = False

    return X, basis