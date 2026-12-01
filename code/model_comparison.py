

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import adaboost_analysis as A

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
RS = A.RANDOM_STATE
SLOT, INK, INK_SOFT, SURFACE, SIGNAL = A.SLOT, A.INK, A.INK_SOFT, A.SURFACE, A.SIGNAL


def text_data():
    c = pd.read_csv(CLEAN / "complaints_clean.csv.gz", low_memory=False)
    c["summary"] = c["summary"].fillna("").astype(str)
    c = c[c["summary"].str.split().str.len() >= 5]
    c["label"] = np.where(c["crash"], "Crash", "No crash")
    df = c[["odiNumber", "summary", "label"]].reset_index(drop=True)
    tr, te = train_test_split(df, test_size=0.25, random_state=RS, stratify=df["label"])
    return tr, te


def attribute_data():
    """A.build_features plus the complaint ID of every row, rebuilt the same way."""
    _, feat = A.build_features()
    c = pd.read_csv(CLEAN / "complaints_clean.csv.gz", low_memory=False)
    my = pd.read_csv(CLEAN / "vehicle_model_year.csv")
    c = c.merge(my[["make", "model", "model_year", "OverallRating", "RolloverPossibility",
                    "has_fcw", "has_ldw", "n_recalls"]],
                on=["make", "model", "model_year"], how="inner")
    keep = c[["vehicle_age_at_incident", "days_to_report", "model_year", "OverallRating",
              "RolloverPossibility", "has_fcw", "has_ldw", "n_recalls"]].notna().all(axis=1)
    ids = c.loc[keep, "odiNumber"].reset_index(drop=True)
    assert len(ids) == len(feat), "row alignment with the attribute features failed"
    assert (c.loc[keep, "crash"].values == (feat["label"] == "Crash").values).all()
    Xtr, Xte, ytr, yte, *_ = A.split(feat)
    return Xtr, Xte, ytr, yte, ids


def score(name, family, y, pred):
    m = A.metrics(name, y, pred)
    m["inputs"] = family
    return m


if __name__ == "__main__":
    print("=" * 72)
    print("ALL SUPERVISED MODELS ON ONE COMMON TEST SET")
    print("=" * 72)

    ttr, tte = text_data()
    Xtr, Xte, ytr, yte, ids = attribute_data()
    id_tr, id_te = ids.loc[Xtr.index].values, ids.loc[Xte.index].values

    common = sorted(set(tte["odiNumber"]) & set(id_te))
    # No model may have trained on a common row.
    assert not set(common) & set(ttr["odiNumber"]) and not set(common) & set(id_tr)
    pd.Series(common, name="odiNumber").to_csv(CLEAN / "model_comparison_common_ids.csv", index=False)
    print(f"    text test {len(tte):,} | attribute test {len(Xte):,} | common {len(common):,}")

    t_common = tte.set_index("odiNumber").loc[common]
    a_order = pd.Series(np.arange(len(id_te)), index=id_te)[common].values
    Xc, yc = Xte.iloc[a_order], yte.iloc[a_order]
    assert (yc.values == t_common["label"].values).all(), "labels disagree across families"
    print(f"    crash share in the common set: {(yc == 'Crash').mean():.2%} "
          f"({(yc == 'Crash').sum()} crashes)")

    rows_full, rows_common = [], []

    # ---- text models -------------------------------------------------
    vec = CountVectorizer(stop_words="english", min_df=5, max_features=6000)
    Vtr, Vte = vec.fit_transform(ttr["summary"]), vec.transform(tte["summary"])
    Vc = vec.transform(t_common["summary"])
    for name, m in (("Multinomial NB", MultinomialNB(alpha=1.0)),
                    ("Bernoulli NB", BernoulliNB(alpha=1.0, binarize=0.5)),
                    ("Logistic regression", LogisticRegression(C=1.0, solver="liblinear",
                                                               max_iter=2000))):
        m.fit(Vtr, ttr["label"])
        rows_full.append(score(name, "narrative text", tte["label"], m.predict(Vte)))
        rows_common.append(score(name, "narrative text", t_common["label"], m.predict(Vc)))

    # ---- attribute models --------------------------------------------
    tree = DecisionTreeClassifier(criterion="gini", max_depth=3, class_weight="balanced",
                                  random_state=RS).fit(Xtr, ytr)
    rows_full.append(score("Decision tree (Part 3)", "vehicle attributes", yte, tree.predict(Xte)))
    rows_common.append(score("Decision tree (Part 3)", "vehicle attributes", yc, tree.predict(Xc)))

    ada_s = pd.read_csv(CLEAN / "ada_chosen_settings.csv").iloc[0]
    w = compute_sample_weight("balanced", ytr) if ada_s["start_weights"] == "balanced" else None
    ada = A.stumps(int(ada_s["n_estimators"]), float(ada_s["learning_rate"])).fit(Xtr, ytr, sample_weight=w)
    for X_, y_, rows in ((Xte, yte, rows_full), (Xc, yc, rows_common)):
        p = np.where(A.crash_score(ada, X_) > ada_s["threshold"], "Crash", "No crash")
        rows.append(score("AdaBoost", "vehicle attributes", y_, p))

    gb_s = pd.read_csv(CLEAN / "gb_chosen_settings.csv").iloc[0]
    gb = GradientBoostingClassifier(n_estimators=int(gb_s["n_trees"]), learning_rate=float(gb_s["learning_rate"]),
                                    max_depth=int(gb_s["max_depth"]), random_state=RS).fit(Xtr, ytr)
    pos = list(gb.classes_).index("Crash")
    for X_, y_, rows in ((Xte, yte, rows_full), (Xc, yc, rows_common)):
        p = np.where(gb.predict_proba(X_)[:, pos] > gb_s["threshold"], "Crash", "No crash")
        rows.append(score("Gradient boosting", "vehicle attributes", y_, p))

    xg_s = pd.read_csv(CLEAN / "xgb_chosen_settings.csv").iloc[0]
    xg = xgb.XGBClassifier(n_estimators=int(xg_s["n_trees"]), max_depth=int(xg_s["max_depth"]),
                           reg_lambda=float(xg_s["reg_lambda"]), learning_rate=float(xg_s["learning_rate"]),
                           tree_method="hist", random_state=RS, n_jobs=-1).fit(Xtr, (ytr == "Crash").astype(int))
    for X_, y_, rows in ((Xte, yte, rows_full), (Xc, yc, rows_common)):
        p = np.where(xg.predict_proba(X_)[:, 1] > xg_s["threshold"], "Crash", "No crash")
        rows.append(score("XGBoost", "vehicle attributes", y_, p))

    maj = "No crash"
    rows_common.append(score("Majority-class baseline", "none", yc, np.full(len(yc), maj)))

    full = pd.DataFrame(rows_full).set_index("model")
    com = pd.DataFrame(rows_common).set_index("model")

    # Each refit must reproduce its own tab's published full-test F1.
    published = {
        "Multinomial NB": ("nb_results.csv", "Multinomial NB"),
        "Bernoulli NB": ("nb_results.csv", "Bernoulli NB"),
        "Logistic regression": ("reg_logistic_results.csv", None),
        "Decision tree (Part 3)": ("dt_results.csv", "Tree 1: gini, depth 3"),
        "AdaBoost": ("ada_results.csv", None),
        "Gradient boosting": ("gb_results.csv", None),
        "XGBoost": ("xgb_results.csv", None),
    }
    for m, (f, key) in published.items():
        pub = pd.read_csv(CLEAN / f)
        row = pub[pub["model"] == key].iloc[0] if key else pub.iloc[0]
        assert abs(row["f1_crash"] - full.loc[m, "f1_crash"]) < 1e-3, f"{m} does not reproduce {f}"
    print("    every model reproduces its published full-test F1")

    out = com[["inputs", "accuracy", "precision_crash", "recall_crash", "f1_crash"]].join(
        full[["accuracy", "f1_crash"]].rename(columns={"accuracy": "own_test_accuracy",
                                                       "f1_crash": "own_test_f1_crash"}))
    out = out.round(4)
    out.insert(0, "n_common_test", len(common))
    out.to_csv(CLEAN / "model_comparison.csv")
    print("\n" + out.drop(columns="n_common_test").to_string())

    ranked = out.drop(index="Majority-class baseline").sort_values("f1_crash", ascending=False)
    best, second = ranked.index[0], ranked.index[1]
    print(f"\n    best on the common set: {best} F1 {ranked.iloc[0]['f1_crash']:.4f}, "
          f"ahead of {second} by {ranked.iloc[0]['f1_crash'] - ranked.iloc[1]['f1_crash']:+.4f}")
    att = ranked[ranked["inputs"] == "vehicle attributes"]
    print(f"    best attribute model: {att.index[0]} F1 {att.iloc[0]['f1_crash']:.4f}")

    # ---- figure ------------------------------------------------------
    r = out.drop(index="Majority-class baseline").sort_values("f1_crash")
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    y = np.arange(len(r))
    cols = [SIGNAL if i == "narrative text" else SLOT[0] for i in r["inputs"]]
    ax.barh(y, r["f1_crash"] * 100, color=cols, height=0.62)
    for i, (f1, acc) in enumerate(zip(r["f1_crash"], r["accuracy"])):
        ax.text(f1 * 100 + 0.8, i, f"F1 {f1:.3f}   accuracy {acc:.1%}", va="center",
                fontsize=9.5, color=INK)
    ax.set_yticks(y, r.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"F1 on the Crash class (%), common test set of {len(common):,} complaints")
    ax.set_title("Every supervised model, scored on the same test complaints")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SIGNAL, label="reads the owner's narrative"),
                       Patch(color=SLOT[0], label="reads vehicle and report attributes")],
              loc="lower right")
    A.frame(ax, axis="x"); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    A.save(fig, "cmp_fig_all_models.png")
    print("done.")
