
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (average_precision_score, f1_score, log_loss,
                             precision_recall_curve)
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import adaboost_analysis as A          # shared data prep, split, style, helpers

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"
RANDOM_STATE = A.RANDOM_STATE

LEARNING_RATES = [0.03, 0.1, 0.3]
DEPTHS = [2, 3, 5, 7]
MAX_TREES = 600

SLOT, INK, INK_SOFT, GRID, SURFACE, SIGNAL = A.SLOT, A.INK, A.INK_SOFT, A.GRID, A.SURFACE, A.SIGNAL
frame, save = A.frame, A.save


def gbm(n, lr, depth):
    return GradientBoostingClassifier(n_estimators=n, learning_rate=lr, max_depth=depth,
                                      random_state=RANDOM_STATE)


def crash_prob(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index("Crash")]


# ======================================================================
# TUNING ON THE VALIDATION SET
# ======================================================================

def tune(Xfit, yfit, Xval, yval):
    """Fit every (learning rate, depth) pair once with MAX_TREES trees and
    read validation log loss, error rate and average precision after every
    tree with staged_predict_proba. Selection: lowest validation log loss,
    the quantity gradient boosting itself minimises."""
    print("\n[3] TUNING learning_rate AND max_depth ON VALIDATION DATA")
    yv = (yval == "Crash").astype(int).values
    yf = (yfit == "Crash").astype(int).values
    rows, train_curves = [], {}
    for lr in LEARNING_RATES:
        for d in DEPTHS:
            m = gbm(MAX_TREES, lr, d).fit(Xfit, yfit)
            pos = list(m.classes_).index("Crash")
            for k, pr in enumerate(m.staged_predict_proba(Xval), start=1):
                p = pr[:, pos]
                rows.append({"learning_rate": lr, "max_depth": d, "n_trees": k,
                             "val_log_loss": log_loss(yv, p, labels=[0, 1]),
                             "val_error": float(((p >= 0.5) != yv).mean()),
                             "val_avg_precision": average_precision_score(yv, p)})
            # training deviance for the overfitting picture
            train_curves[(lr, d)] = [log_loss(yf, pr[:, pos], labels=[0, 1])
                                     for pr in m.staged_predict_proba(Xfit)]
            g = pd.DataFrame(rows[-MAX_TREES:])
            b = g.loc[g["val_log_loss"].idxmin()]
            print(f"    lr={lr:<5} depth={d}  best val log loss {b['val_log_loss']:.5f} at "
                  f"{int(b['n_trees'])} trees | after {MAX_TREES}: {g['val_log_loss'].iloc[-1]:.5f} "
                  f"| val AP at best {b['val_avg_precision']:.4f}", flush=True)
    curves = pd.DataFrame(rows)
    best = curves.loc[curves["val_log_loss"].idxmin()]
    lr, d, n = float(best["learning_rate"]), int(best["max_depth"]), int(best["n_trees"])
    print(f"    -> chosen: learning_rate={lr}, max_depth={d}, n_trees={n} "
          f"(val log loss {best['val_log_loss']:.5f}, val AP {best['val_avg_precision']:.4f})")

    # Decision cut-off chosen on the same validation set (max F1, Crash class).
    m = gbm(n, lr, d).fit(Xfit, yfit)
    p = crash_prob(m, Xval)
    pr, rc, t = precision_recall_curve(yv, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    i = int(np.argmax(f))
    thr = float(t[i])
    print(f"    -> cut-off chosen on validation: P(crash) > {thr:.4f} (val F1 {f[i]:.4f}, "
          f"precision {pr[i]:.3f}, recall {rc[i]:.3f}; cut-off 0.5 gives F1 "
          f"{f1_score(yv, p >= 0.5, zero_division=0):.4f})")
    chosen = {"learning_rate": lr, "max_depth": d, "n_trees": n, "threshold": round(thr, 5),
              "val_log_loss": round(float(best["val_log_loss"]), 5),
              "val_avg_precision": round(float(best["val_avg_precision"]), 5),
              "val_f1_at_threshold": round(float(f[i]), 5)}
    curves.round(6).to_csv(CLEAN / "gb_validation_curves.csv", index=False)
    pd.DataFrame([chosen]).to_csv(CLEAN / "gb_chosen_settings.csv", index=False)
    thr_curve = pd.DataFrame({"threshold": t, "precision": pr[:-1], "recall": rc[:-1], "f1": f})
    return curves, train_curves, chosen, thr_curve


# ======================================================================
# RESULT FIGURES
# ======================================================================

def fig_validation_curves(curves, chosen):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, lr in zip(axes, LEARNING_RATES):
        for i, d in enumerate(DEPTHS):
            g = curves[(curves["learning_rate"] == lr) & (curves["max_depth"] == d)]
            ax.plot(g["n_trees"], g["val_log_loss"], color=SLOT[i], lw=1.9, label=f"depth {d}")
            b = g.loc[g["val_log_loss"].idxmin()]
            ax.scatter([b["n_trees"]], [b["val_log_loss"]], s=34, color=SLOT[i],
                       edgecolor=SURFACE, linewidth=1.2, zorder=4)
        if lr == chosen["learning_rate"]:
            ax.scatter([chosen["n_trees"]], [chosen["val_log_loss"]], s=110, facecolor="none",
                       edgecolor=SIGNAL, linewidth=2, zorder=5)
            ax.annotate(f"chosen: {chosen['n_trees']} trees,\ndepth {chosen['max_depth']}",
                        xy=(chosen["n_trees"], chosen["val_log_loss"]), xytext=(30, 40),
                        textcoords="offset points", fontsize=10, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=1))
        ax.set_title(f"learning rate {lr:g}", fontsize=11.5)
        ax.set_xlabel("Number of trees")
        frame(ax)
    axes[0].set_ylabel("Validation log loss (lower is better)")
    axes[0].legend(loc="upper right")
    lo = curves["val_log_loss"].min()
    axes[0].set_ylim(lo - 0.002, lo + 0.035)
    fig.suptitle("Validation error as trees are added, for every learning rate and depth",
                 fontsize=13, fontweight="bold", color=INK, y=1.03)
    save(fig, "gb_fig_validation_curves.png")


def fig_overfit(curves, train_curves, chosen):
    """Training against validation loss: the overfitting picture."""
    lr_hi, d_hi = max(LEARNING_RATES), max(DEPTHS)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (lr, d), title in ((a1, (chosen["learning_rate"], chosen["max_depth"]), "Chosen settings"),
                               (a2, (lr_hi, d_hi), "Fastest, deepest settings")):
        g = curves[(curves["learning_rate"] == lr) & (curves["max_depth"] == d)]
        tr = train_curves[(lr, d)]
        ax.plot(range(1, len(tr) + 1), tr, color=SLOT[0], lw=2, label="training set")
        ax.plot(g["n_trees"], g["val_log_loss"], color=SIGNAL, lw=2, label="validation set")
        b = g.loc[g["val_log_loss"].idxmin()]
        ax.axvline(b["n_trees"], color=INK_SOFT, lw=1)
        ax.annotate(f"validation best\nat {int(b['n_trees'])} trees",
                    xy=(b["n_trees"], b["val_log_loss"]), xytext=(40, -45),
                    textcoords="offset points", fontsize=10, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=1))
        ax.set_title(f"{title}: learning rate {lr:g}, depth {d}", fontsize=11.5)
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Log loss")
        lo = min(min(tr), g["val_log_loss"].min())
        hi = max(g["val_log_loss"].max(), tr[0])
        ax.set_ylim(lo - 0.01, hi + 0.015)
        ax.legend(loc="center right")
        frame(ax)
    save(fig, "gb_fig_overfitting.png")


def fig_threshold(thr_curve, chosen):
    tc = thr_curve
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(tc["threshold"], tc["precision"] * 100, color=SLOT[0], lw=2, label="Precision (Crash)")
    ax.plot(tc["threshold"], tc["recall"] * 100, color=SLOT[1], lw=2, label="Recall (Crash)")
    ax.plot(tc["threshold"], tc["f1"] * 100, color=SIGNAL, lw=2.4, label="F1 (Crash)")
    ax.axvline(chosen["threshold"], color=INK_SOFT, lw=1)
    ax.axvline(0.5, color=GRID, lw=1.2)
    ax.annotate(f"chosen cut-off {chosen['threshold']:.3f}\nvalidation F1 {chosen['val_f1_at_threshold']:.3f}",
                xy=(chosen["threshold"], chosen["val_f1_at_threshold"] * 100),
                xytext=(40, 50), textcoords="offset points", fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=1))
    ax.text(0.51, 96, "default\ncut-off 0.5", fontsize=9, color=INK_SOFT, va="top")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cut-off on the predicted probability of a crash")
    ax.set_ylabel("Percent, validation set")
    ax.set_title("Choosing the decision cut-off on validation data")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    frame(ax)
    save(fig, "gb_fig_threshold.png")


def fig_vs_adaboost(res):
    r = res[res["model"].str.startswith(("Gradient", "AdaBoost", "Part 3")) &
            ~res["model"].str.contains("default cut-off")]
    metrics_ = ["accuracy", "precision_crash", "recall_crash", "f1_crash"]
    nice = ["Accuracy", "Precision\n(Crash)", "Recall\n(Crash)", "F1\n(Crash)"]
    x = np.arange(len(metrics_))
    w = 0.8 / len(r)
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    for i, (_, row) in enumerate(r.iterrows()):
        ax.bar(x + (i - (len(r) - 1) / 2) * w, [row[m] * 100 for m in metrics_], w,
               color=SLOT[i], label=row["model"], edgecolor=SURFACE, linewidth=1.5)
    base = res[res["model"] == "Majority-class baseline"]["accuracy"].iloc[0] * 100
    ax.axhline(base, color=INK_SOFT, lw=1.2)
    ax.text(len(metrics_) - 0.5, base + 1.5, f"majority-class baseline accuracy {base:.1f}%",
            ha="right", fontsize=9.5, color=INK_SOFT)
    ax.set_xticks(x, nice)
    ax.set_ylabel("Percent, on the same 20,154 test complaints")
    ax.set_title("Gradient boosting against AdaBoost and the Part 3 tree")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9)
    ax.set_ylim(0, 105)
    frame(ax)
    save(fig, "gb_fig_vs_adaboost.png")


def fig_importance(model, cols, n=12):
    imp = pd.Series(model.feature_importances_, index=cols).sort_values().tail(n)
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.barh([c.replace("_", " ") for c in imp.index], imp.values * 100, color=SLOT[0], height=0.68)
    ax.set_title("Which attributes the boosted trees relied on")
    ax.set_xlabel("Share of total impurity reduction (%)")
    frame(ax, axis="x"); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    save(fig, "gb_fig_importance.png")
    return pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)


# ======================================================================
# CONCEPT DIAGRAMS
# ======================================================================

def _toy():
    rng = np.random.default_rng(12)
    x = np.sort(rng.uniform(0, 10, 120))
    y = np.sin(x) + 0.3 * x + rng.normal(0, 0.35, x.size)
    return x, y


def concept_running_sum():
    """Gradient boosting for squared error on a 1-D example: each panel adds
    trees fitted to the residuals of the sum so far."""
    x, y = _toy()
    X = x[:, None]
    lr = 0.3
    F = np.full_like(y, y.mean())
    snaps, k = {}, 0
    for k in range(1, 61):
        r = y - F
        t = DecisionTreeRegressor(max_depth=2).fit(X, r)
        F = F + lr * t.predict(X)
        if k in (1, 3, 10, 60):
            snaps[k] = F.copy()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, (k, Fk) in zip(axes, snaps.items()):
        ax.scatter(x, y, s=14, color="#b9c4d0", edgecolor="none")
        ax.plot(x, Fk, color=SIGNAL, lw=2.4)
        ax.set_title(f"after {k} tree{'s' if k > 1 else ''}", fontsize=11.5)
        ax.set_xticks([])
        frame(ax, axis="both")
    axes[0].set_ylabel("target")
    fig.suptitle("The model is a running sum: start from the average, then keep adding small "
                 "trees, each scaled by the learning rate", fontsize=12, color=INK, y=1.05)
    save(fig, "gb_concept_running_sum.png")


def concept_residuals():
    """One boosting step: residuals of the current model are the negative
    gradient of squared-error loss, and the next tree is fitted to them."""
    x, y = _toy()
    X = x[:, None]
    F0 = np.full_like(y, y.mean())
    t1 = DecisionTreeRegressor(max_depth=2).fit(X, y - F0)
    F1 = F0 + 0.5 * t1.predict(X)
    r = y - F1
    t2 = DecisionTreeRegressor(max_depth=2).fit(X, r)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2))
    a1.scatter(x, y, s=14, color="#b9c4d0", edgecolor="none", label="data")
    a1.plot(x, F1, color=SIGNAL, lw=2.4, label="current model")
    for xi, yi, fi in zip(x[::4], y[::4], F1[::4]):
        a1.plot([xi, xi], [yi, fi], color=SLOT[0], lw=0.9, alpha=0.7)
    a1.set_title("1. Current model and its errors", fontsize=11.5)
    a1.legend(loc="upper left")
    a2.axhline(0, color=GRID, lw=1.2)
    a2.scatter(x, r, s=14, color=SLOT[0], edgecolor="none")
    a2.set_title("2. Residuals = negative gradient\nof squared-error loss", fontsize=11.5)
    a2.set_ylabel("y − current prediction")
    a3.axhline(0, color=GRID, lw=1.2)
    a3.scatter(x, r, s=14, color="#b9c4d0", edgecolor="none")
    a3.plot(x, t2.predict(X), color=SLOT[2], lw=2.6, drawstyle="steps-mid")
    a3.set_title("3. Next small tree is fitted to the residuals\nand added, scaled by the learning rate",
                 fontsize=11.5)
    for ax in (a1, a2, a3):
        ax.set_xticks([])
        frame(ax, axis="both")
    save(fig, "gb_concept_residuals.png")


def concept_learning_rate():
    """Training vs held-out error on the toy problem for a small and a large
    learning rate: too many trees eventually overfit."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 300); y = np.sin(x) + 0.3 * x + rng.normal(0, 0.5, x.size)
    xt = rng.uniform(0, 10, 300); yt = np.sin(xt) + 0.3 * xt + rng.normal(0, 0.5, xt.size)
    X, XT = x[:, None], xt[:, None]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for i, lr in enumerate((0.05, 0.8)):
        F, FT = np.full_like(y, y.mean()), np.full_like(yt, y.mean())
        tr, te = [], []
        for _ in range(300):
            t = DecisionTreeRegressor(max_depth=4).fit(X, y - F)
            F += lr * t.predict(X); FT += lr * t.predict(XT)
            tr.append(np.mean((y - F) ** 2)); te.append(np.mean((yt - FT) ** 2))
        ax.plot(tr, color=SLOT[i * 2], lw=1.6, ls=(0, (3, 2)), label=f"learning rate {lr}: training")
        ax.plot(te, color=SLOT[i * 2], lw=2.4, label=f"learning rate {lr}: new data")
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Mean squared error")
    ax.set_title("A small learning rate learns slowly; a large one overfits sooner")
    ax.legend(loc="upper right", fontsize=9)
    frame(ax)
    save(fig, "gb_concept_learning_rate.png")


# ======================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("GRADIENT BOOSTING  --  predicting a crash from structured attributes")
    print("=" * 72)

    before, feat = A.build_features()
    Xtr, Xte, ytr, yte, Xfit, Xval, yfit, yval = A.split(feat)
    Xtr.assign(label=ytr).head(400).to_csv(CLEAN / "gb_train_sample.csv", index=False)
    Xte.assign(label=yte).head(400).to_csv(CLEAN / "gb_test_sample.csv", index=False)

    curves, train_curves, chosen, thr_curve = tune(Xfit, yfit, Xval, yval)

    print("\n[4] FINAL MODEL: refit on the whole training set, scored once on test")
    model = gbm(chosen["n_trees"], chosen["learning_rate"], chosen["max_depth"]).fit(Xtr, ytr)
    p_te = crash_prob(model, Xte)
    pred = np.where(p_te > chosen["threshold"], "Crash", "No crash")
    pred_05 = np.where(p_te >= 0.5, "Crash", "No crash")
    yt = (yte == "Crash").astype(int)
    print(f"    test log loss {log_loss(yt, p_te):.5f} | test average precision "
          f"{average_precision_score(yt, p_te):.4f}")

    ada = pd.read_csv(CLEAN / "ada_results.csv")
    res = pd.concat([
        pd.DataFrame([A.metrics(f"Gradient boosting ({chosen['n_trees']} trees, depth "
                                f"{chosen['max_depth']}, lr {chosen['learning_rate']:g})", yte, pred)]),
        ada[ada["model"].str.startswith(("AdaBoost (", "Part 3", "Majority"))],
        pd.DataFrame([A.metrics("Gradient boosting at the default cut-off 0.5", yte, pred_05)]),
    ], ignore_index=True).round(4)
    print(res.to_string(index=False))
    res.to_csv(CLEAN / "gb_results.csv", index=False)

    print("\n[5] FIGURES")
    concept_running_sum()
    concept_residuals()
    concept_learning_rate()
    show = ["vehicle_age", "days_to_report", "overall_rating", "rollover_prob", "has_fcw",
            "seg_Electric", "seg_SUV", "seg_Sedan", "cmp_AIR BAGS", "cmp_ENGINE",
            "cmp_SERVICE BRAKES", "cmp_OTHER", "label"]
    A.table_png(before.drop(columns=["model_year", "n_recalls"]),
                f"BEFORE encoding: {len(before):,} labelled complaints, 'segment' and "
                "'component' are still text", "gb_sample_before.png")
    A.table_png(feat[show], f"AFTER one-hot encoding: {feat.shape[1]-1} numeric features "
                "(a subset shown), label in the last column", "gb_sample_encoded.png")
    A.table_png(Xtr.assign(label=ytr)[show],
                f"TRAINING set: {len(Xtr):,} rows (75%); {len(Xval):,} of them held out "
                "again for validation", "gb_sample_train.png")
    A.table_png(Xte.assign(label=yte)[show],
                f"TESTING set: {len(Xte):,} rows (25%), the same rows AdaBoost and the "
                "Part 3 tree were tested on", "gb_sample_test.png")
    fig_validation_curves(curves, chosen)
    fig_overfit(curves, train_curves, chosen)
    fig_threshold(thr_curve, chosen)
    A.fig_confusion(yte, pred, f"Gradient boosting, {chosen['n_trees']} trees, depth "
                    f"{chosen['max_depth']}", "gb_fig_confusion.png")
    fig_vs_adaboost(res)
    imp = fig_importance(model, list(Xtr.columns))
    imp.round(5).rename("importance").to_csv(CLEAN / "gb_feature_importance.csv")
    print("\n    top importances:", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(6).items()))
    print("done.")
