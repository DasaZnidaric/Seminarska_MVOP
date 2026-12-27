import numpy as np
import pandas as pd

from experiment_config import RESULTS_DIR

CRITERIA = [
    "success_pct",
    "abstention_pct",
    "p95_seconds",
    "cost_per_100_eur"
]

BENEFIT = [True, True, False, False]

AHP_MATRIX = np.array([
    [1,   1,   5,   7],
    [1,   1,   5,   7],
    [1/5, 1/5, 1,   3],
    [1/7, 1/7, 1/3, 1]
], dtype=float)


# ==========================================
# 1. AHP
# ==========================================

def ahp_weights(matrix):

    eigenvalues, eigenvectors = np.linalg.eig(matrix)

    index = np.argmax(eigenvalues.real)

    lambda_max = eigenvalues[index].real

    weights = np.abs(eigenvectors[:, index].real)
    weights = weights / weights.sum()

    n = len(matrix)

    ci = (lambda_max - n) / (n - 1)

    ri = 0.90
    cr = ci / ri

    return weights, lambda_max, ci, cr


def ahp_alternatives(data, weights):

    x = data[CRITERIA].to_numpy(dtype=float)

    priorities = np.zeros_like(x)

    for j in range(len(CRITERIA)):

        column = x[:, j]

        if np.allclose(column, column[0]):
            values = np.ones(len(column))

        elif BENEFIT[j]:
            values = column

        else:
            values = 1 / np.maximum(column, 1e-12)

        priorities[:, j] = values / values.sum()

    scores = priorities @ weights

    result = pd.DataFrame(
        priorities,
        columns=CRITERIA
    )

    result.insert(0, "system", data["system"].values)

    result["score"] = scores

    result["rank"] = result["score"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    return result.sort_values("rank")


# ==========================================
# 2. TOPSIS
# ==========================================

def topsis(data, weights):

    x = data[CRITERIA].to_numpy(dtype=float)

    norms = np.sqrt((x ** 2).sum(axis=0))

    normalized = np.divide(
        x,
        norms,
        out=np.zeros_like(x),
        where=norms != 0
    )

    weighted = normalized * weights

    ideal = np.array([
        weighted[:, j].max()
        if BENEFIT[j]
        else weighted[:, j].min()
        for j in range(len(CRITERIA))
    ])

    antiideal = np.array([
        weighted[:, j].min()
        if BENEFIT[j]
        else weighted[:, j].max()
        for j in range(len(CRITERIA))
    ])

    d_plus = np.linalg.norm(
        weighted - ideal,
        axis=1
    )

    d_minus = np.linalg.norm(
        weighted - antiideal,
        axis=1
    )

    denominator = d_plus + d_minus

    scores = np.divide(
        d_minus,
        denominator,
        out=np.full(len(x), 0.5),
        where=denominator != 0
    )

    result = pd.DataFrame({
        "system": data["system"].values,
        "d_plus": d_plus,
        "d_minus": d_minus,
        "score": scores
    })

    result["rank"] = result["score"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    details = {
        "normalized": normalized,
        "weighted": weighted,
        "ideal": ideal,
        "antiideal": antiideal
    }

    return result.sort_values("rank"), details


# ==========================================
# 3. PROMETHEE II
# ==========================================

# Pragovi indiference q
Q = np.array([0, 0, 0.5, 0])

# Pragovi stroge preference p
P = np.array([10, 10, 10, 1])


def preference(difference, q, p):

    if difference <= q:
        return 0.0

    if difference >= p:
        return 1.0

    return (difference - q) / (p - q)


def promethee(data, weights):

    x = data[CRITERIA].to_numpy(dtype=float)

    n = len(x)

    pi = np.zeros((n, n))

    for a in range(n):

        for b in range(n):

            if a == b:
                continue

            for j in range(len(CRITERIA)):

                if BENEFIT[j]:
                    d = x[a, j] - x[b, j]
                else:
                    d = x[b, j] - x[a, j]

                pi[a, b] += weights[j] * preference(
                    d, Q[j], P[j]
                )

    if n > 1:

        phi_plus = pi.sum(axis=1) / (n - 1)
        phi_minus = pi.sum(axis=0) / (n - 1)

    else:

        phi_plus = np.zeros(n)
        phi_minus = np.zeros(n)

    phi = phi_plus - phi_minus

    result = pd.DataFrame({
        "system": data["system"].values,
        "phi_plus": phi_plus,
        "phi_minus": phi_minus,
        "phi": phi
    })

    result["rank"] = result["phi"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    return result.sort_values("rank"), pi


# ==========================================
# 4. DEXi – kvalitativna pravila
# ==========================================

def quality_level(value):

    if value >= 95:
        return 2  # visoka

    if value >= 83.3333:
        return 1  # srednja

    return 0      # nizka


def speed_level(value):

    if value <= 3:
        return 2  # hitra

    if value <= 15:
        return 1  # srednja

    return 0      # počasna


def cost_level(value):

    if value == 0:
        return 2  # nizki

    if value <= 1:
        return 1  # srednji

    return 0      # visoki


def dexi(data, scenario="quality"):

    rows = []

    for _, row in data.iterrows():

        success = quality_level(row["success_pct"])
        abstention = quality_level(row["abstention_pct"])
        speed = speed_level(row["p95_seconds"])
        cost = cost_level(row["cost_per_100_eur"])

        quality = min(success, abstention)
        efficiency = min(speed, cost)

        if quality == 0:
            final = 0

        elif scenario == "speed":

            if efficiency == 0:
                final = 0

            elif quality == 2 and efficiency == 2:
                final = 2

            else:
                final = 1

        else:

            if quality == 2 and efficiency >= 1:
                final = 2

            else:
                final = 1

        rows.append({
            "system": row["system"],
            "success": ["nizka", "srednja", "visoka"][success],
            "abstention": ["nizka", "srednja", "visoka"][abstention],
            "speed": ["počasna", "srednja", "hitra"][speed],
            "cost": ["visoki", "srednji", "nizki"][cost],
            "quality": ["nizka", "srednja", "visoka"][quality],
            "efficiency": ["nizka", "srednja", "visoka"][efficiency],
            "evaluation": [
                "neprimerna",
                "primerna",
                "zelo primerna"
            ][final],
            "score": final
        })

    result = pd.DataFrame(rows)

    result["rank"] = result["score"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    return result.sort_values("rank")


# ==========================================
# 5. ANALIZA OBČUTLJIVOSTI
# ==========================================

def sensitivity(data, base_weights):

    scenarios = {
        "AHP": base_weights,
        "Kakovost dokazov": np.array([
            0.45, 0.45, 0.07, 0.03
        ]),
        "Hitrost obdelave": np.array([
            0.20, 0.20, 0.55, 0.05
        ])
    }

    rows = []

    for name, weights in scenarios.items():

        a = ahp_alternatives(data, weights)
        t, _ = topsis(data, weights)
        p, _ = promethee(data, weights)

        d = dexi(
            data,
            scenario=(
                "speed"
                if name == "Hitrost obdelave"
                else "quality"
            )
        )

        for method, result in [
            ("AHP", a),
            ("TOPSIS", t),
            ("PROMETHEE II", p),
            ("DEXi", d)
        ]:

            winners = result.loc[
                result["rank"] == 1,
                "system"
            ]

            rows.append({
                "scenario": name,
                "method": method,
                "best": ", ".join(winners)
            })

    return pd.DataFrame(rows)


# ==========================================
# 6. LEAVE-ONE-FIRE-OUT
# ==========================================

def leave_one_fire_out(evaluated, weights):

    rows = []

    for fire in evaluated["fire"].unique():

        subset = evaluated[
            evaluated["fire"] != fire
        ]

        metrics = []

        for system, group in subset.groupby("system"):

            solvable = group[
                group["type"] != "missing_data"
            ]

            missing = group[
                group["type"] == "missing_data"
            ]

            success = solvable["correct"].mean() * 100
            abstention = missing["correct"].mean() * 100

            invented = group["invented_ids"].sum()

            eligible = (
                success >= 100 * 20 / 24
                and abstention >= 100 * 10 / 12
                and invented == 0
            )

            metrics.append({
                "system": system,
                "success_pct": success,
                "abstention_pct": abstention,
                "p95_seconds": np.percentile(
                    group["elapsed_seconds"], 95
                ),
                "cost_per_100_eur": 0.0,
                "eligible": eligible
            })

        metrics = pd.DataFrame(metrics)

        eligible = metrics[
            metrics["eligible"]
        ].reset_index(drop=True)

        if eligible.empty:

            rows.append({
                "excluded_fire": fire,
                "method": "Vse",
                "best": "Odložitev uvedbe"
            })

            continue

        a = ahp_alternatives(eligible, weights)
        t, _ = topsis(eligible, weights)
        p, _ = promethee(eligible, weights)
        d = dexi(eligible)

        for method, result in [
            ("AHP", a),
            ("TOPSIS", t),
            ("PROMETHEE II", p),
            ("DEXi", d)
        ]:

            winners = result.loc[
                result["rank"] == 1,
                "system"
            ]

            rows.append({
                "excluded_fire": fire,
                "method": method,
                "best": ", ".join(winners),
                "eligible": ", ".join(
                    eligible["system"]
                )
            })

    return pd.DataFrame(rows)


# ==========================================
# 7. GLAVNI PROGRAM
# ==========================================

def main():

    metrics = pd.read_csv(
        RESULTS_DIR / "metrics.csv"
    )

    evaluated = pd.read_csv(
        RESULTS_DIR / "evaluated_results.csv"
    )

    data = metrics[
        metrics["eligible"]
    ].reset_index(drop=True)

    weights, lambda_max, ci, cr = ahp_weights(
        AHP_MATRIX
    )

    print("\nAHP UTEŽI")

    weights_df = pd.DataFrame({
        "criterion": CRITERIA,
        "weight": weights
    })

    print(weights_df.to_string(index=False))

    print("\nLambda max:", lambda_max)
    print("CI:", ci)
    print("CR:", cr)

    if cr > 0.1:
        raise ValueError(
            "AHP matrika ni dovolj konsistentna."
        )

    weights_df.to_csv(
        RESULTS_DIR / "ahp_weights.csv",
        index=False
    )

    if data.empty:
        print("Priporočilo: odložitev uvedbe.")
        return

    a = ahp_alternatives(data, weights)
    t, details = topsis(data, weights)
    p, pi = promethee(data, weights)
    d = dexi(data)

    s = sensitivity(data, weights)

    loo = leave_one_fire_out(
        evaluated,
        weights
    )

    outputs = {
        "ahp_results": a,
        "topsis_results": t,
        "promethee_results": p,
        "dexi_results": d,
        "sensitivity_results": s,
        "leave_one_fire_out": loo
    }

    for name, result in outputs.items():

        print("\n" + "=" * 60)
        print(name.upper())
        print("=" * 60)

        print(result.to_string(index=False))

        result.to_csv(
            RESULTS_DIR / f"{name}.csv",
            index=False
        )

    pd.DataFrame(
        pi,
        index=data["system"],
        columns=data["system"]
    ).to_csv(
        RESULTS_DIR / "promethee_preferences.csv"
    )

    pd.DataFrame(
        details["normalized"],
        index=data["system"],
        columns=CRITERIA
    ).to_csv(
        RESULTS_DIR / "topsis_normalized.csv"
    )

    pd.DataFrame(
        details["weighted"],
        index=data["system"],
        columns=CRITERIA
    ).to_csv(
        RESULTS_DIR / "topsis_weighted.csv"
    )

    pd.DataFrame({
        "criterion": CRITERIA,
        "ideal": details["ideal"],
        "antiideal": details["antiideal"]
    }).to_csv(
        RESULTS_DIR / "topsis_ideals.csv",
        index=False
    )

    print("\nVse odločitvene metode izračunane.")


if __name__ == "__main__":
    main()