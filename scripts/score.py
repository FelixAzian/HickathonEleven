
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import minimize
import joblib


# ============================================================
# 1. CONFIGURATION
# ============================================================

FEATURES = [
    "nrc_V_mean",
    "nrc_A_mean",
    "nrc_D_mean",
    "ctx_negative_high_arousal_fraction",
    "en_confrontation_density",
    "en_cooperation_density"
]

LABELS = [
    "Valence",
    "Activation",
    "Dominance",
    "Negativite intense",
    "Confrontation",
    "Cooperation"
]

COUNTRIES = {
    "assemblee": "France",
    "senat": "France",
    "uk_commons": "UK",
    "us_congress": "USA"
}

# Sens attendu de chaque variable
SIGNS = np.array([-1, 1, 0, 1, 1, -1], dtype=float)

# Poids du score composite
COMPOSITE_WEIGHTS = SIGNS / np.abs(SIGNS).sum()

SCORE_COLUMNS = [
    "composite_score",
    "pca_score",
    "constrained_pca_score"
]

SCORE_LABELS = [
    "Composite",
    "PCA",
    "PCA contrainte"
]

COLORS = [
    "tab:blue",
    "tab:orange",
    "tab:green"
]

RANDOM_STATE = 42
N_INITIALIZATIONS = 50


# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def load_data(path):

    path = Path(path)

    columns = ["date", "source", *FEATURES]

    print(f"Loading dataset: {path}", flush=True)

    if path.suffix.lower() == ".csv":

        df = pd.read_csv(
            path,
            usecols=columns,
            low_memory=False
        )

    elif path.suffix.lower() in [".xlsx", ".xls"]:

        df = pd.read_excel(
            path,
            usecols=columns
        )

    else:

        raise ValueError(
            f"Unsupported format: {path.suffix}"
        )

    n_initial = len(df)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["country"] = df["source"].map(COUNTRIES)

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=["date", "country", *FEATURES]
    ).copy()

    df = df.sort_values("date").reset_index(drop=True)

    print(
        f"Discours retenus : {len(df)}/{n_initial}",
        flush=True
    )

    return df


# ============================================================
# 3. SEPARATION TEMPORELLE
# ============================================================

def temporal_split(df, cutoff=None):

    if cutoff is None:

        # Les 70 % de discours les plus anciens
        # servent de population de reference
        cutoff = df["date"].quantile(0.7)

    else:

        cutoff = pd.Timestamp(cutoff)

    ref_mask = df["date"] < cutoff
    val_mask = ~ref_mask

    if ref_mask.sum() < 20 or val_mask.sum() < 20:

        raise ValueError(
            "Donnees de reference ou validation insuffisantes"
        )

    df["split"] = np.where(
        ref_mask,
        "reference",
        "validation"
    )

    print(f"\nReference avant {cutoff}")
    print(f"Reference : {ref_mask.sum()} discours")
    print(f"Validation : {val_mask.sum()} discours")

    print(
        pd.crosstab(
            df["country"],
            df["split"]
        )
    )

    return ref_mask, val_mask, cutoff


# ============================================================
# 4. PCA CONTRAINTE
# ============================================================

def constrained_pca(
    X,
    n_init=N_INITIALIZATIONS,
    random_state=RANDOM_STATE
):

    covariance = np.cov(
        X,
        rowvar=False
    )

    # Maximisation de w.T @ covariance @ w
    # SLSQP effectue une minimisation,
    # donc on minimise l'oppose.

    def objective(w):

        return -(w @ covariance @ w)

    def gradient(w):

        return -2 * covariance @ w

    # Contraintes de signe
    bounds = [
        (-1, 0),   # Valence negative
        (0, 1),    # Activation positive
        (0, 0),    # Dominance exclue
        (0, 1),    # Negativite intense positive
        (0, 1),    # Confrontation positive
        (-1, 0)    # Cooperation negative
    ]

    # Contrainte de norme unitaire
    constraints = [{
        "type": "eq",
        "fun": lambda w: np.sum(w ** 2) - 1,
        "jac": lambda w: 2 * w
    }]

    rng = np.random.default_rng(random_state)

    # Premiere initialisation : score composite
    w0 = SIGNS / np.linalg.norm(SIGNS)

    initializations = [w0]

    # Autres initialisations aleatoires admissibles
    for _ in range(n_init - 1):

        w = rng.uniform(
            0,
            1,
            size=len(FEATURES)
        ) * SIGNS

        w /= np.linalg.norm(w)

        initializations.append(w)

    # Ajouter des initialisations aux frontieres
    for j in range(len(FEATURES)):

        if SIGNS[j] != 0:

            w = np.zeros(len(FEATURES))
            w[j] = SIGNS[j]

            initializations.append(w)

    best_result = None
    successful_runs = 0

    # Optimisation multi-start
    for initial_w in initializations:

        result = minimize(
            objective,
            initial_w,
            jac=gradient,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={
                "maxiter": 1000,
                "ftol": 1e-10
            }
        )

        feasible = (
            np.isfinite(result.x).all()
            and abs(np.linalg.norm(result.x) - 1) < 1e-6
            and all(
                lo - 1e-6 <= x <= hi + 1e-6
                for x, (lo, hi) in zip(result.x, bounds)
            )
        )

        if result.success and feasible:

            successful_runs += 1

            if (
                best_result is None
                or result.fun < best_result.fun
            ):

                best_result = result

    if best_result is None:

        raise RuntimeError(
            "Echec de la PCA contrainte"
        )

    w = best_result.x

    # Variance de la projection
    projected_variance = (
        w @ covariance @ w
    )

    # Part de variance totale expliquee
    explained_ratio = (
        projected_variance / np.trace(covariance)
    )

    print(
        f"\nPCA contrainte : "
        f"{successful_runs}/{len(initializations)} "
        f"optimisations convergentes"
    )

    return w, explained_ratio


# ============================================================
# 5. STANDARDISATION FINALE DES SCORES
# ============================================================

def normalize_score(score, ref_mask):

    ref_score = score[
        ref_mask.to_numpy()
    ]

    mu = ref_score.mean()
    sigma = ref_score.std()

    if sigma < 1e-12:

        raise ValueError(
            "Variance du score trop faible"
        )

    normalized = (score - mu) / sigma

    return normalized, mu, sigma


# ============================================================
# 6. CONSTRUCTION DES TROIS SCORES
# ============================================================

def compute_scores(df, ref_mask, val_mask):

    # Standardisation apprise uniquement
    # sur la population de reference
    scaler = StandardScaler()

    scaler.fit(
        df.loc[ref_mask, FEATURES]
    )

    X = scaler.transform(df[FEATURES])

    X_ref = X[ref_mask.to_numpy()]
    X_val = X[val_mask.to_numpy()]

    # --------------------------------------------------------
    # SCORE 1 : COMPOSITE
    # --------------------------------------------------------

    w_composite = COMPOSITE_WEIGHTS.copy()

    composite = X @ w_composite

    # --------------------------------------------------------
    # SCORE 2 : PCA CLASSIQUE
    # --------------------------------------------------------

    pca = PCA(n_components=len(FEATURES))

    pca.fit(X_ref)

    w_pca = pca.components_[0].copy()

    # Orientation du signe de la PCA
    # pour maximiser son alignement avec le composite
    if np.dot(w_pca, w_composite) < 0:

        w_pca = -w_pca

    pca_score = (
        (X - pca.mean_) @ w_pca
    )

    # --------------------------------------------------------
    # SCORE 3 : PCA CONTRAINTE
    # --------------------------------------------------------

    w_constrained, constrained_variance = (
        constrained_pca(X_ref)
    )

    constrained_score = X @ w_constrained

    # --------------------------------------------------------
    # STANDARDISATION FINALE
    # --------------------------------------------------------

    raw_scores = [
        composite,
        pca_score,
        constrained_score
    ]

    normalization = {}

    for name, score in zip(
        SCORE_COLUMNS,
        raw_scores
    ):

        normalized, mu, sigma = normalize_score(
            score,
            ref_mask
        )

        df[name] = normalized

        normalization[name] = {
            "mean": mu,
            "std": sigma
        }

    # --------------------------------------------------------
    # STABILITE TEMPORELLE DE LA PCA CLASSIQUE
    # --------------------------------------------------------

    pca_val = PCA(n_components=len(FEATURES))
    pca_val.fit(X_val)

    w_pca_val = pca_val.components_[0]

    stability_pca = abs(
        np.dot(w_pca, w_pca_val)
    )

    # --------------------------------------------------------
    # STABILITE TEMPORELLE DE LA PCA CONTRAINTE
    # --------------------------------------------------------

    w_constrained_val, _ = constrained_pca(
        X_val
    )

    stability_constrained = np.dot(
        w_constrained,
        w_constrained_val
    )

    # --------------------------------------------------------
    # VARIANCE EXPLIQUEE PAR LE COMPOSITE
    # --------------------------------------------------------

    covariance = np.cov(
        X_ref,
        rowvar=False
    )

    w_comp_unit = (
        w_composite
        / np.linalg.norm(w_composite)
    )

    composite_variance = (
        w_comp_unit @ covariance @ w_comp_unit
        / np.trace(covariance)
    )

    # --------------------------------------------------------
    # ALIGNEMENT AVEC LA DIRECTION COMPOSITE
    # --------------------------------------------------------

    alignment_pca = np.dot(
        w_pca,
        w_comp_unit
    )

    alignment_constrained = np.dot(
        w_constrained,
        w_comp_unit
    )

    print("\n" + "=" * 60)
    print("DIAGNOSTICS")
    print("=" * 60)

    print(
        f"Variance composite : "
        f"{100 * composite_variance:.2f} %"
    )

    print(
        f"Variance PCA : "
        f"{100 * pca.explained_variance_ratio_[0]:.2f} %"
    )

    print(
        f"Variance PCA contrainte : "
        f"{100 * constrained_variance:.2f} %"
    )

    print(
        f"Stabilite PCA : "
        f"{stability_pca:.4f}"
    )

    print(
        f"Stabilite PCA contrainte : "
        f"{stability_constrained:.4f}"
    )

    print(
        f"Alignement PCA/composite : "
        f"{alignment_pca:.4f}"
    )

    print(
        f"Alignement PCA contrainte/composite : "
        f"{alignment_constrained:.4f}"
    )

    weights = pd.DataFrame({
        "feature": FEATURES,
        "composite": w_composite,
        "pca": w_pca,
        "constrained_pca": w_constrained,

        "composite_unit": w_comp_unit,

        "pca_contribution": w_pca ** 2,

        "constrained_contribution":
            w_constrained ** 2
    })

    print("\nPoids :")
    print(weights.to_string(index=False))

    diagnostics = pd.DataFrame({
        "method": SCORE_LABELS,

        "explained_variance": [
            composite_variance,
            pca.explained_variance_ratio_[0],
            constrained_variance
        ],

        "stability": [
            1.0,
            stability_pca,
            stability_constrained
        ],

        "alignment_composite": [
            1.0,
            alignment_pca,
            alignment_constrained
        ]
    })

    models = {
        "scaler": scaler,
        "pca": pca,
        "features": FEATURES,
        "weights": {
            "composite": w_composite,
            "pca": w_pca,
            "constrained_pca": w_constrained
        },
        "pca_center": pca.mean_,
        "normalization": normalization
    }

    return (
        df,
        weights,
        diagnostics,
        pca,
        models
    )


# ============================================================
# 7. CORRELATIONS ET COHERENCE SEMANTIQUE
# ============================================================

def evaluate_scores(df):

    val = df.loc[
        df["split"] == "validation"
    ].copy()

    columns = FEATURES + SCORE_COLUMNS

    corr = val[columns].corr(
        method="spearman"
    )

    feature_corr = corr.loc[
        FEATURES,
        SCORE_COLUMNS
    ]

    score_corr = corr.loc[
        SCORE_COLUMNS,
        SCORE_COLUMNS
    ]

    print("\nCorrelations avec les features :")
    print(feature_corr)

    print("\nCorrelations entre les scores :")
    print(score_corr)

    # --------------------------------------------------------
    # Coherence semantique
    # Moyenne des correlations orientees selon le sens attendu
    # --------------------------------------------------------

    active = SIGNS != 0

    semantic = []

    for score in SCORE_COLUMNS:

        correlations = (
            feature_corr[score].to_numpy()
        )

        directional_corr = (
            SIGNS[active] * correlations[active]
        )

        semantic.append({
            "score": score,

            "semantic_alignment":
                directional_corr.mean(),

            "correct_signs":
                int((directional_corr > 0).sum()),

            "n_expected_signs":
                int(active.sum())
        })

    semantic = pd.DataFrame(semantic)

    print("\nCoherence semantique :")
    print(semantic.to_string(index=False))

    # --------------------------------------------------------
    # Accord par pays
    # --------------------------------------------------------

    agreement = []

    groups = [("ALL", val)]

    groups.extend(
        list(val.groupby("country"))
    )

    for country, group in groups:

        c = group[SCORE_COLUMNS].corr(
            method="spearman"
        )

        agreement.append({

            "country": country,
            "n": len(group),

            "composite_vs_pca": c.loc[
                "composite_score",
                "pca_score"
            ],

            "composite_vs_constrained": c.loc[
                "composite_score",
                "constrained_pca_score"
            ],

            "pca_vs_constrained": c.loc[
                "pca_score",
                "constrained_pca_score"
            ]
        })

    agreement = pd.DataFrame(agreement)

    print("\nAccord entre scores par pays :")
    print(agreement.to_string(index=False))

    # --------------------------------------------------------
    # Distribution des scores par pays
    # --------------------------------------------------------

    country_diagnostics = (
        val.groupby("country")[SCORE_COLUMNS]
        .agg(["mean", "std", "median", "min", "max"])
    )

    return (
        feature_corr,
        score_corr,
        semantic,
        agreement,
        country_diagnostics
    )


# ============================================================
# 8. GRAPHIQUES DE DIAGNOSTIC
# ============================================================

def plot_diagnostics(
    df,
    weights,
    diagnostics,
    pca,
    feature_corr,
    score_corr,
    output,
    no_show=False
):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(19, 11)
    )

    # --------------------------------------------------------
    # 1. Variance expliquee par la PCA
    # --------------------------------------------------------

    ax = axes[0, 0]

    ax.bar(
        np.arange(1, len(FEATURES) + 1),
        100 * pca.explained_variance_ratio_,
        color="steelblue"
    )

    ax.set_xlabel("Composante")
    ax.set_ylabel("Variance expliquee (%)")
    ax.set_title("Variance expliquee par la PCA")
    ax.grid(axis="y", alpha=0.2)

    # --------------------------------------------------------
    # 2. Variance expliquee par les trois scores
    # --------------------------------------------------------

    ax = axes[0, 1]

    bars = ax.bar(
        SCORE_LABELS,
        100 * diagnostics["explained_variance"],
        color=COLORS
    )

    ax.bar_label(
        bars,
        fmt="%.1f %%"
    )

    ax.set_ylabel("Variance expliquee (%)")
    ax.set_title("Comparaison des projections")
    ax.set_ylim(
        0,
        100 * diagnostics["explained_variance"].max() + 8
    )
    ax.grid(axis="y", alpha=0.2)

    # --------------------------------------------------------
    # 3. Poids des trois methodes
    # Tous les vecteurs sont de norme 1
    # --------------------------------------------------------

    ax = axes[0, 2]

    y = np.arange(len(FEATURES))
    height = 0.23

    ax.barh(
        y - height,
        weights["composite_unit"],
        height,
        label="Composite",
        color=COLORS[0]
    )

    ax.barh(
        y,
        weights["pca"],
        height,
        label="PCA",
        color=COLORS[1]
    )

    ax.barh(
        y + height,
        weights["constrained_pca"],
        height,
        label="PCA contrainte",
        color=COLORS[2]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_yticks(y)
    ax.set_yticklabels(LABELS)
    ax.invert_yaxis()

    ax.set_title("Poids normalises des scores")
    ax.legend(fontsize=8)

    # --------------------------------------------------------
    # 4. Composite vs PCA contrainte
    # --------------------------------------------------------

    ax = axes[1, 0]

    val = df.loc[
        df["split"] == "validation"
    ]

    # Sous-echantillonnage pour la visualisation uniquement
    sample = val.sample(
        n=min(6000, len(val)),
        random_state=RANDOM_STATE
    )

    for country, group in sample.groupby("country"):

        ax.scatter(
            group["composite_score"],
            group["constrained_pca_score"],
            s=12,
            alpha=0.3,
            label=country
        )

    ax.set_xlabel("Composite")
    ax.set_ylabel("PCA contrainte")
    ax.set_title("Accord sur validation")
    ax.legend()

    # --------------------------------------------------------
    # 5. Correlations avec les variables
    # --------------------------------------------------------

    ax = axes[1, 1]

    matrix = feature_corr.to_numpy()

    im = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(SCORE_COLUMNS))
    )

    ax.set_xticklabels(
        SCORE_LABELS,
        rotation=20
    )

    ax.set_yticks(
        np.arange(len(FEATURES))
    )

    ax.set_yticklabels(LABELS)

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=10
            )

    ax.set_title(
        "Correlations de Spearman"
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.045
    )

    # --------------------------------------------------------
    # 6. Correlations entre les trois scores
    # --------------------------------------------------------

    ax = axes[1, 2]

    matrix = score_corr.to_numpy()

    im = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        np.arange(len(SCORE_COLUMNS))
    )

    ax.set_yticks(
        np.arange(len(SCORE_COLUMNS))
    )

    ax.set_xticklabels(
        SCORE_LABELS,
        rotation=25
    )

    ax.set_yticklabels(SCORE_LABELS)

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center"
            )

    ax.set_title("Accord entre les trois scores")

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.045
    )

    # --------------------------------------------------------
    # SAUVEGARDE
    # --------------------------------------------------------

    fig.suptitle(
        "Comparaison des indices de tension politique",
        fontsize=17
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        output / "score_diagnostics.png",
        dpi=180,
        bbox_inches="tight"
    )

    if not no_show:

        plt.show()

    plt.close(fig)


# ============================================================
# 9. PROGRAMME PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/x_train_final.csv"
    )

    parser.add_argument(
        "--output",
        default="results/scores_constrained"
    )

    parser.add_argument(
        "--cutoff",
        default=None
    )

    parser.add_argument(
        "--no-show",
        action="store_true"
    )

    args = parser.parse_args()

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Chargement
    df = load_data(args.data)

    # Separation temporelle
    ref_mask, val_mask, cutoff = temporal_split(
        df,
        args.cutoff
    )

    # Construction des scores
    df, weights, diagnostics, pca, models = (
        compute_scores(
            df,
            ref_mask,
            val_mask
        )
    )

    # Evaluation
    (
        feature_corr,
        score_corr,
        semantic,
        agreement,
        country_diagnostics
    ) = evaluate_scores(df)

    # --------------------------------------------------------
    # EXPORT DES RESULTATS
    # --------------------------------------------------------

    df.to_csv(
        output / "scored_speeches.csv",
        index=False
    )

    weights.to_csv(
        output / "weights.csv",
        index=False
    )

    diagnostics.to_csv(
        output / "diagnostics.csv",
        index=False
    )

    feature_corr.to_csv(
        output / "feature_correlations.csv"
    )

    score_corr.to_csv(
        output / "score_correlations.csv"
    )

    semantic.to_csv(
        output / "semantic_alignment.csv",
        index=False
    )

    agreement.to_csv(
        output / "agreement_by_country.csv",
        index=False
    )

    country_diagnostics.to_csv(
        output / "country_diagnostics.csv"
    )

    variance = pd.DataFrame({
        "component": np.arange(
            1,
            len(FEATURES) + 1
        ),
        "explained_variance":
            pca.explained_variance_ratio_
    })

    variance.to_csv(
        output / "variance.csv",
        index=False
    )

    models["cutoff"] = cutoff

    joblib.dump(
        models,
        output / "score_model.joblib"
    )

    # Graphiques
    plot_diagnostics(
        df,
        weights,
        diagnostics,
        pca,
        feature_corr,
        score_corr,
        output,
        args.no_show
    )

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print(f"Resultats : {output.resolve()}")
    print("=" * 60)


if __name__ == "__main__":

    main()
