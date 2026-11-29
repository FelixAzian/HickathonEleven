import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# ============================================================
# 1. CONFIGURATION
# ============================================================

FEATURES = {
    "nrc_V_mean": "Valence",
    "nrc_A_mean": "Activation",
    "nrc_D_mean": "Dominance",
    "ctx_negative_high_arousal_fraction": "Negativite a forte activation",
    "en_confrontation_density": "Confrontation",
    "en_cooperation_density": "Cooperation",
}

COUNTRIES = {
    "assemblee": "France",
    "senat": "France",
    "uk_commons": "UK",
    "us_congress": "USA"
}

COLORS = {
    "France": "tab:blue",
    "UK": "tab:green",
    "USA": "tab:red"
}

# None = evenement international
EVENTS = [
    ("Brexit", "2016-06-23", "UK"),
    ("Trump_election", "2016-11-08", "USA"),
    ("Gilets_jaunes", "2018-11-17", "France"),
    ("Covid_confinement", "2020-03-17", None),
    ("Biden_election", "2020-11-03", "USA"),
    ("Reforme_retraites", "2023-01-19", "France"),
    ("Dissolution", "2024-06-09", "France"),
    ("Crise_financiere", "2008-09-15", None),
    ("Invasion_Ukraine", "2022-02-24", None),
]

# Bornes des intervalles temporels
EDGES = np.arange(-12, 13, 3)

# Indices des trimestres relatifs
K = np.arange(-4, 4)

# Centres des intervalles pour les graphiques
MID = EDGES[:-1] + 1.5

MIN_SPEECHES = 1
LOW_N = 5

# Affichage des graphiques
SHOW_PLOTS = True


# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def load_data(path):

    print(f"\nLoading dataset: {path}", flush=True)

    path = Path(path)

    columns = ["date", "source", *FEATURES]

    # Chargement selon le format du fichier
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
            f"Unsupported file format: {path.suffix}"
        )

    # Conversion des dates
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Association des institutions aux pays
    df["country"] = df["source"].map(COUNTRIES)

    # Conversion des variables numériques
    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Suppression des dates et pays invalides
    df = df.dropna(
        subset=["date", "country"]
    ).copy()

    print(f"\nNumber of speeches: {len(df)}")

    print("\nSpeeches per country:")
    print(df["country"].value_counts())

    print("\nMissing values:")
    print(df[list(FEATURES)].isna().sum())

    print("\nDate coverage per country:")
    print(
        df.groupby("country")["date"]
        .agg(["min", "max", "count"])
    )

    return df


# ============================================================
# 3. CONSTRUCTION DES INTERVALLES TRIMESTRIELS
# ============================================================

def build_event_panel(df, event_date, feature):

    date = pd.Timestamp(event_date)

    # Intervalles definis relativement a la date exacte
    bounds = [
        date + pd.DateOffset(months=int(m))
        for m in EDGES
    ]

    data = df[
        ["date", "country", feature]
    ].dropna().copy()

    data["quarter"] = pd.cut(
        data["date"],
        bins=bounds,
        labels=K,
        right=False
    )

    data = data.dropna(
        subset=["quarter"]
    ).copy()

    data["quarter"] = data["quarter"].astype(int)

    # Moyenne de la variable pour chaque pays et trimestre
    panel = (
        data.groupby(["country", "quarter"])[feature]
        .agg(
            value="mean",
            n="size"
        )
        .reset_index()
    )

    panel = panel.loc[
        panel["n"] >= MIN_SPEECHES
    ].copy()

    return panel


# ============================================================
# 4. COURBES CENTREES PAR PAYS
# ============================================================

def country_curves(panel):

    # Moyenne des trimestres precedant l'evenement
    baseline = (
        panel.loc[panel["quarter"] < 0]
        .groupby("country")["value"]
        .mean()
    )

    out = panel.copy()

    out["baseline"] = out["country"].map(baseline)

    # Variation par rapport au niveau pre-evenement
    out["delta"] = (
        out["value"] - out["baseline"]
    )

    return out


# ============================================================
# 5. REGRESSION A EFFETS FIXES
#    Pour les evenements nationaux uniquement
# ============================================================

def adjusted_curve(panel, treated):

    # Identification des pays temoins
    controls = []

    for country, group in panel.loc[
        panel["country"] != treated
    ].groupby("country"):

        has_pre = (group["quarter"] < 0).any()
        has_post = (group["quarter"] >= 0).any()

        if has_pre and has_post:
            controls.append(country)

    data = panel.loc[
        panel["country"].isin([treated, *controls])
    ].copy()

    # Trimestres disponibles dans le pays traite
    treated_quarters = set(
        data.loc[
            data["country"] == treated,
            "quarter"
        ]
    )

    # Trimestres disponibles chez les temoins
    control_quarters = set(
        data.loc[
            data["country"] != treated,
            "quarter"
        ]
    )

    # Trimestres comparables
    common = sorted(
        treated_quarters & control_quarters
    )

    pre = [k for k in common if k < 0]

    if not pre or not any(k >= 0 for k in common):

        return (
            pd.DataFrame(),
            "Pas de periodes pre/post comparables"
        )

    data = data.loc[
        data["quarter"].isin(common)
    ].copy()

    # Conserver les temoins observes avant et apres
    controls = [
        country
        for country in controls
        if (
            data.loc[
                data["country"] == country,
                "quarter"
            ] < 0
        ).any()
        and (
            data.loc[
                data["country"] == country,
                "quarter"
            ] >= 0
        ).any()
    ]

    data = data.loc[
        data["country"].isin([treated, *controls])
    ].copy()

    # Mise a jour des trimestres comparables
    common = sorted(
        set(
            data.loc[
                data["country"] == treated,
                "quarter"
            ]
        )
        &
        set(
            data.loc[
                data["country"] != treated,
                "quarter"
            ]
        )
    )

    data = data.loc[
        data["quarter"].isin(common)
    ].copy()

    pre = [k for k in common if k < 0]

    if not pre or not any(k >= 0 for k in common):

        return (
            pd.DataFrame(),
            "Pas de temoin pre/post commun"
        )

    # Dernier trimestre pre-evenement disponible
    reference = max(pre)

    dummy_names = {}

    for k in common:

        if k == reference:
            continue

        name = f"D_m{-k}" if k < 0 else f"D_p{k}"

        data[name] = (
            (data["country"] == treated)
            & (data["quarter"] == k)
        ).astype(int)

        dummy_names[k] = name

    # Modele a effets fixes pays et trimestres
    formula = (
        "value ~ C(country) + C(quarter) + "
        + " + ".join(dummy_names.values())
    )

    ols = smf.ols(
        formula,
        data=data
    )

    # Verification du rang
    X = ols.exog

    if np.linalg.matrix_rank(X) < X.shape[1]:

        return (
            pd.DataFrame(),
            "Effets fixes non identifiables"
        )

    model = ols.fit()

    # Extraction des coefficients
    beta = {
        k: float(model.params[name])
        for k, name in dummy_names.items()
    }

    beta[reference] = 0.0

    # Recentrage sur la moyenne des periodes pre-evenement
    shift = np.mean([
        beta[k] for k in pre
    ])

    rows = []

    for k in common:

        sub = data.loc[
            data["quarter"] == k
        ]

        n_treated = sub.loc[
            sub["country"] == treated,
            "n"
        ].sum()

        n_control = sub.loc[
            sub["country"] != treated,
            "n"
        ].sum()

        available_controls = sorted(
            sub.loc[
                sub["country"] != treated,
                "country"
            ].unique()
        )

        rows.append({
            "quarter": k,
            "beta": beta[k] - shift,
            "n_treated": int(n_treated),
            "n_control": int(n_control),
            "controls": ",".join(available_controls),
            "n_pre_periods": len(pre),
            "residual_df": int(model.df_resid)
        })

    return pd.DataFrame(rows), ""


# ============================================================
# 6. AFFICHAGE D'UNE COURBE
# ============================================================

def draw_curve(
    ax,
    series,
    color,
    label,
    n=None
):

    # Les trimestres manquants restent NaN
    y = series.reindex(K).to_numpy(dtype=float)

    ax.plot(
        MID,
        y,
        "o-",
        color=color,
        label=label,
        linewidth=2,
        markersize=5
    )

    # Signaler les periodes contenant peu de discours
    if n is not None:

        counts = n.reindex(K).to_numpy(dtype=float)

        low = (
            (counts < LOW_N)
            & np.isfinite(y)
        )

        ax.scatter(
            MID[low],
            y[low],
            facecolors="white",
            edgecolors=color,
            s=45,
            zorder=5
        )


# ============================================================
# 7. CONFIGURATION DES GRAPHIQUES
# ============================================================

def decorate(ax, centered=True):

    if centered:

        ax.axhline(
            0,
            color="black",
            linewidth=0.8,
            linestyle="--"
        )

    # Date de l'evenement
    ax.axvline(
        0,
        color="grey",
        linestyle="--"
    )

    # Zone post-evenement
    ax.axvspan(
        0,
        12,
        color="grey",
        alpha=0.07
    )

    ax.set_xticks(EDGES)
    ax.set_xlim(-12, 12)

    ax.set_xlabel(
        "Mois relatifs a l'evenement"
    )

    if centered:

        ax.set_ylabel(
            "Variation par rapport a la reference"
        )

    else:

        ax.set_ylabel("Score moyen")

    ax.grid(alpha=0.2)


# ============================================================
# 8. PROGRAMME PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/x_train_final.csv"
    )

    parser.add_argument(
        "--output",
        default="results/event_study_train"
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Enregistrer sans afficher les graphiques"
    )

    args = parser.parse_args()

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data(args.data)

    curves = []
    adjusted = []
    errors = []

    # ========================================================
    # BOUCLE SUR LES EVENEMENTS
    # ========================================================

    for event, date, treated in EVENTS:

        print("\n" + "=" * 70)
        print(f"Event: {event}")
        print(f"Date: {date}")
        print(
            f"Country: {treated if treated else 'International'}"
        )
        print("=" * 70, flush=True)

        # Graphiques centres
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(16, 9)
        )

        # Graphiques bruts
        fig_raw, axes_raw = plt.subplots(
            2,
            3,
            figsize=(16, 9)
        )

        # ====================================================
        # BOUCLE SUR LES SIX VARIABLES
        # ====================================================

        for (feature, label), ax, ax_raw in zip(
            FEATURES.items(),
            axes.flat,
            axes_raw.flat
        ):

            print(f"\nFeature: {feature}")

            panel = build_event_panel(
                df,
                date,
                feature
            )

            if panel.empty:

                print("No data")

                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    transform=ax.transAxes
                )

                ax_raw.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    transform=ax_raw.transAxes
                )

                ax.set_title(label)
                ax_raw.set_title(label)

                decorate(ax)
                decorate(ax_raw, centered=False)

                continue

            # Courbes centrees
            cc = country_curves(panel)

            curves.append(
                cc.assign(
                    event=event,
                    date_event=date,
                    feature=feature
                )
            )

            # Nombre de discours par pays et trimestre
            coverage = panel.pivot(
                index="country",
                columns="quarter",
                values="n"
            )

            print(coverage)

            # ================================================
            # COURBES PAR PAYS
            # ================================================

            for country, group in cc.groupby("country"):

                group = group.set_index("quarter")

                # Valeurs brutes
                draw_curve(
                    ax_raw,
                    group["value"],
                    COLORS[country],
                    country,
                    group["n"]
                )

                # Valeurs centrees
                if group["delta"].notna().any():

                    draw_curve(
                        ax,
                        group["delta"],
                        COLORS[country],
                        country,
                        group["n"]
                    )

            # ================================================
            # REGRESSION POUR LES EVENEMENTS NATIONAUX
            # ================================================

            if treated is not None:

                adj, error = adjusted_curve(
                    panel,
                    treated
                )

                if error:

                    errors.append({
                        "event": event,
                        "feature": feature,
                        "error": error
                    })

                    print(f"Regression warning: {error}")

                else:

                    adjusted.append(
                        adj.assign(
                            event=event,
                            date_event=date,
                            feature=feature,
                            country=treated
                        )
                    )

                    group = adj.set_index("quarter")

                    # Effectif minimum entre traite et temoins
                    n_min = group[
                        ["n_treated", "n_control"]
                    ].min(axis=1)

                    draw_curve(
                        ax,
                        group["beta"],
                        "black",
                        "Effet relatif ajuste",
                        n_min
                    )

                    print("Adjusted coefficients:")

                    print(
                        adj[
                            ["quarter", "beta"]
                        ].to_string(index=False)
                    )

            # ================================================
            # TITRES ET LEGENDES
            # ================================================

            for a, centered in [
                (ax, True),
                (ax_raw, False)
            ]:

                a.set_title(label)

                decorate(
                    a,
                    centered=centered
                )

                if a.get_legend_handles_labels()[0]:

                    a.legend(fontsize=8)

        # ====================================================
        # SAUVEGARDE DES DEUX GRAPHIQUES
        # ====================================================

        figures = [
            (
                fig,
                "centered",
                "Ecart a la moyenne pre-evenement"
            ),
            (
                fig_raw,
                "raw",
                "Moyennes trimestrielles brutes"
            )
        ]

        for f, suffix, subtitle in figures:

            f.suptitle(
                f"{event.replace('_', ' ')} - {date}\n"
                f"{subtitle}",
                fontsize=16
            )

            f.text(
                0.5,
                0.012,
                "Cercles vides : moins de 5 discours. "
                "Analyse descriptive sans intervalles de confiance.",
                ha="center",
                fontsize=9
            )

            f.tight_layout(
                rect=(0, 0.035, 1, 0.93)
            )

            filename = output / f"{event}_{suffix}.png"

            f.savefig(
                filename,
                dpi=180,
                bbox_inches="tight"
            )

            print(f"Saved: {filename}", flush=True)

        # ====================================================
        # AFFICHAGE A L'ECRAN
        # ====================================================

        if SHOW_PLOTS and not args.no_show:

            print(
                "Close the figures to continue.",
                flush=True
            )

            # Affiche les deux figures de l'evenement
            plt.show(block=True)

        plt.close(fig)
        plt.close(fig_raw)

        print(f"\n{event}: completed", flush=True)

    # ========================================================
    # 9. EXPORT DES RESULTATS
    # ========================================================

    if curves:

        country_results = pd.concat(
            curves,
            ignore_index=True
        )

        country_results.to_csv(
            output / "country_curves.csv",
            index=False
        )

    if adjusted:

        adjusted_results = pd.concat(
            adjusted,
            ignore_index=True
        )

        adjusted_results.to_csv(
            output / "adjusted_effects.csv",
            index=False
        )

    else:

        pd.DataFrame().to_csv(
            output / "adjusted_effects.csv",
            index=False
        )

    pd.DataFrame(
        errors,
        columns=["event", "feature", "error"]
    ).to_csv(
        output / "errors.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print(f"Results saved in: {output.resolve()}")
    print(f"Number of regression errors: {len(errors)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
