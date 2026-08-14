import os
import numpy as np
import pandas as pd

RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32,
      8: 1.41, 9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56,
      14: 1.57, 15: 1.59}


def load_matrix(path, sheet=0, index_col=0):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet, index_col=index_col, header=0)
    elif ext == ".csv":
        df = pd.read_csv(path, index_col=index_col)
    else:
        raise ValueError(f"Formato no soportado: {ext} (usa .csv, .xlsx o .xls)")
    labels = list(df.index.astype(str))
    return df.to_numpy(dtype=float), labels


def load_criteria(path, sheet=0):
    return load_matrix(path, sheet)


def load_alternatives(path, sheet=0, exclude=None):
    if isinstance(path, (list, tuple)):
        pairs = [load_matrix(p, s) for p, s in zip(path, sheet)]
    else:
        xl = pd.ExcelFile(path)
        names = sheet if isinstance(sheet, (list, tuple)) else xl.sheet_names
        if exclude:
            names = [n for n in names if n not in set([exclude])]
        pairs = [load_matrix(path, s) for s in names]
    matrices = [m for m, _ in pairs]
    labels = [l for _, l in pairs]
    return matrices, labels


def validate(matrix):
    A = np.asarray(matrix, dtype=float)
    if A.shape[0] != A.shape[1]:
        raise ValueError("La matriz debe ser cuadrada")
    n = A.shape[0]
    if not np.allclose(A, 1.0 / A.T, rtol=1e-3) or not np.allclose(np.diag(A), 1.0):
        raise ValueError("Matriz inválida: debe cumplir a_ij = 1/a_ji y a_ii = 1")
    return A


def eigen_weights(matrix):
    A = validate(matrix)
    vals, vecs = np.linalg.eig(A)
    i = int(np.argmax(vals.real))
    lam_max = vals[i].real
    w = np.abs(vecs[:, i].real)
    w = w / w.sum()
    return w, lam_max


def geometric_weights(matrix):
    A = validate(matrix)
    w = np.exp(np.mean(np.log(A), axis=1))
    return w / w.sum()


def aggregate_geometric(matrices):
    A = np.stack([validate(m) for m in matrices])
    return np.exp(np.mean(np.log(A), axis=0))


def consistency(matrix):
    A = validate(matrix)
    n = A.shape[0]
    w, lam_max = eigen_weights(A)
    ci = (lam_max - n) / (n - 1) if n > 1 else 0.0
    cr = ci / RI[n] if n > 2 else 0.0
    return {"n": n, "lambda_max": lam_max, "ci": ci, "ri": RI[n], "cr": cr}


def ahp(criteria, alternatives):
    w_c, lam_c = eigen_weights(criteria)
    cc = consistency(criteria)
    if cc["cr"] > 0.1:
        print(f"AVISO: CR de criterios = {cc['cr']:.3f} > 0.10 (juicios inconsistentes)")
    scores = []
    crs = []
    for A in alternatives:
        w, lam = eigen_weights(A)
        c = consistency(A)
        scores.append(w)
        crs.append(c["cr"])
        if c["cr"] > 0.1:
            print(f"AVISO: CR de matriz alternativa = {c['cr']:.3f} > 0.10")
    S = np.array(scores).T
    priorities = S @ w_c
    return {"w_criteria": w_c, "w_alternatives": S, "priorities": priorities,
            "cr_criteria": cc, "cr_alternatives": crs}


def sensitivity(weights, delta=0.10, labels=None):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    n = w.size
    base = w.copy()
    scenarios = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            w_new = w.copy()
            w_new[i] += delta
            w_new[j] -= delta
            w_new = np.clip(w_new, 0.0, None)
            s = w_new.sum()
            if s == 0:
                continue
            w_new = w_new / s
            scenarios[(i, j, delta)] = w_new
    return {"base": base, "scenarios": scenarios}


def report(criteria_names, alternative_names, result):
    line = "-" * 56
    print(f"\n{line}")
    print("PESOS DE CRITERIOS")
    print(line)
    for name, w in zip(criteria_names, result["w_criteria"]):
        print(f"{name:<24} {w:.3f}")
    print(f"\nCR criterios: {result['cr_criteria']['cr']:.3f}")
    print(f"\n{line}")
    print("MATRICES DE PREFERENCIA (por criterio)")
    print(line)
    for k, name in enumerate(criteria_names):
        print(f"\n{name}: CR = {result['cr_alternatives'][k]:.3f}")
        for alt, w in zip(alternative_names, result["w_alternatives"][:, k]):
            print(f"  {alt:<24} {w:.3f}")
    print(f"\n{line}")
    print("PRIORIDAD GLOBAL")
    print(line)
    order = np.argsort(result["priorities"])[::-1]
    for i in order:
        print(f"{alternative_names[i]:<24} {result['priorities'][i]:.3f}")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    criterios = np.array([
        [1, 3, 5],
        [1 / 3, 1, 3],
        [1 / 5, 1 / 3, 1],
    ])

    alternativas = [
        np.array([[1, 2, 5], [1 / 2, 1, 3], [1 / 5, 1 / 3, 1]]),
        np.array([[1, 1 / 3, 1 / 2], [3, 1, 2], [2, 1 / 2, 1]]),
        np.array([[1, 2, 1 / 2], [1 / 2, 1, 1 / 3], [2, 3, 1]]),
    ]

    res = ahp(criterios, alternativas)
    report(["Precio", "Calidad", "Servicio"],
           ["A", "B", "C"], res)
    print(f"\nPesos base: {res['w_criteria'].round(3)}")
    sen = sensitivity(res["w_criteria"], delta=0.05)
    ejemplo = sen["scenarios"][(0, 1, 0.05)]
    print(f"Escenario (+5% Precio, -5% Calidad): {ejemplo.round(3)}")
