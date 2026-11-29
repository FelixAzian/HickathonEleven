import pandas as pd

# ==========================================
# 1. Chargement des datasets
# ==========================================

# France, UK, USA
df_main = pd.read_csv(
    "data/x_train_final.csv",
    usecols=["date", "source"]
)

# Italie
df_italy = pd.read_csv(
    "data/x_Italia.csv",
    usecols=lambda c: c in ["date", "source"]
)

# Identifier les discours italiens
if "source" not in df_italy.columns:
    df_italy["source"] = "italy"
else:
    df_italy["source"] = (
        "italy_" + df_italy["source"].fillna("unknown").astype(str)
    )

# Fusion des deux datasets
df = pd.concat(
    [df_main, df_italy],
    ignore_index=True
)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
    format="mixed"
)

df = df.dropna(subset=["date", "source"])

# ==========================================
# 2. Couverture temporelle
# ==========================================

print("\n=== COUVERTURE DES DONNEES ===\n")

coverage = df.groupby("source")["date"].agg(
    ["count", "min", "max"]
)

print(coverage.to_string())

print("\n=== DISCOURS DEPUIS SEPTEMBRE 2025 ===\n")

print(
    df[df.date >= "2025-09-01"]
    .groupby("source")
    .size()
    .reindex(coverage.index, fill_value=0)
)

# ==========================================
# 3. Liste des événements
# ==========================================

EVENTS = [
    ("Mercosur", "2025-12-18"),
    ("Budget UK", "2025-11-26"),
    ("Retraites", "2025-11-12"),
    ("Asile UK", "2025-11-17"),
    ("Groenland", "2026-01-17"),
    ("COP30", "2025-11-10"),
    ("Grippe NHS", "2025-12-11"),
    ("Referendum Italie", "2026-03-22"),
    ("Iran", "2026-02-28"),
    ("Grok", "2026-01-12"),
]

WINDOW = 60
MIN_SPEECHES = 100
MIN_ACTIVE_DAYS = 5

# ==========================================
# 4. Analyse de faisabilité
# ==========================================

rows = []

for event, date in EVENTS:

    t = pd.Timestamp(date)

    for source, g in df.groupby("source"):

        pre = g[
            (g.date >= t - pd.Timedelta(days=WINDOW))
            & (g.date < t)
        ]

        post = g[
            (g.date >= t)
            & (g.date < t + pd.Timedelta(days=WINDOW))
        ]

        n_pre = len(pre)
        n_post = len(post)

        days_pre = pre.date.dt.normalize().nunique()
        days_post = post.date.dt.normalize().nunique()

        feasible = (
            n_pre >= MIN_SPEECHES
            and n_post >= MIN_SPEECHES
            and days_pre >= MIN_ACTIVE_DAYS
            and days_post >= MIN_ACTIVE_DAYS
        )

        rows.append({
            "event": event,
            "date": date,
            "source": source,
            "n_before": n_pre,
            "n_after": n_post,
            "active_days_before": days_pre,
            "active_days_after": days_post,
            "feasible": feasible
        })

results = pd.DataFrame(rows)

# ==========================================
# 5. Résultats
# ==========================================

print("\n=== TOUS LES RESULTATS ===\n")

print(results.to_string(index=False))

print("\n=== EVENEMENTS EXPLOITABLES ===\n")

print(
    results[results["feasible"]]
    .to_string(index=False)
)

print("\n=== NOMBRE DE SOURCES EXPLOITABLES PAR EVENEMENT ===\n")

print(
    results.groupby("event")["feasible"]
    .sum()
    .sort_values(ascending=False)
)

# ==========================================
# 6. Export
# ==========================================

results.to_csv(
    "event_feasibility.csv",
    index=False
)

coverage.to_csv(
    "data_coverage.csv"
)

# Tableau synthétique événement x institution
pivot = results.pivot(
    index="event",
    columns="source",
    values="feasible"
)

print("\n=== MATRICE DE FAISABILITE ===\n")

print(pivot.to_string())

pivot.to_csv("event_feasibility_matrix.csv")