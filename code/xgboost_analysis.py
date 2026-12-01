

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, precision_recall_curve)

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import adaboost_analysis as A          # shared data prep, split, style, helpers

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"
RANDOM_STATE = A.RANDOM_STATE

DEPTHS = [2, 4, 6, 8]
LAMBDAS = [1, 10, 100]
LEARNING_RATE = 0.05
MAX_ROUNDS = 3000
PATIENCE = 100                 # early stopping: rounds without validation improvement

SLOT, INK, INK_SOFT, GRID, SURFACE, SIGNAL = A.SLOT, A.INK, A.INK_SOFT, A.GRID, A.SURFACE, A.SIGNAL
SEQ = A.SEQ
frame, save = A.frame, A.save


def booster(depth, lam, n=MAX_ROUNDS, early=True):
    kw = dict(n_estimators=n, max_depth=depth, reg_lambda=lam, learning_rate=LEARNING_RATE,
              tree_method="hist", eval_metric=["error", "logloss"], random_state=RANDOM_STATE,
              n_jobs=-1)
    if early:
        kw["early_stopping_rounds"] = PATIENCE     # monitors the LAST metric: logloss
    return xgb.XGBClassifier(**kw)


def to01(y):
    return (y == "Crash").astype(int).values


# ======================================================================
# TUNING WITH EARLY STOPPING ON THE VALIDATION SET
# ======================================================================

def tune(Xfit, yfit, Xval, yval):
    print("\n[3] TUNING max_depth AND reg_lambda, EARLY STOPPING ON VALIDATION DATA")
    yf, yv = to01(yfit), to01(yval)
    grid, curves = [], []
    for d in DEPTHS:
        for lam in LAMBDAS:
            m = booster(d, lam).fit(Xfit, yf, eval_set=[(Xfit, yf), (Xval, yv)], verbose=False)
            ev = m.evals_result()
            n_best = m.best_iteration + 1
            p = m.predict_proba(Xval, iteration_range=(0, n_best))[:, 1]
            grid.append({"max_depth": d, "reg_lambda": lam, "best_rounds": n_best,
                         "rounds_run": len(ev["validation_1"]["logloss"]),
                         "val_log_loss": log_loss(yv, p),
                         "val_accuracy": accuracy_score(yv, p >= 0.5),
                         "val_avg_precision": average_precision_score(yv, p)})
            for k, (tl, vl, ve) in enumerate(zip(ev["validation_0"]["logloss"],
                                                 ev["validation_1"]["logloss"],
                                                 ev["validation_1"]["error"]), start=1):
                curves.append({"max_depth": d, "reg_lambda": lam, "round": k,
                               "train_log_loss": tl, "val_log_loss": vl,
                               "val_accuracy": 1 - ve})
            g = grid[-1]
            print(f"    depth={d} lambda={lam:<4} stopped at {g['rounds_run']:>4} rounds, best "
                  f"{n_best:>4} | val log loss {g['val_log_loss']:.5f} | val acc "
                  f"{g['val_accuracy']:.4f} | val AP {g['val_avg_precision']:.4f}", flush=True)
    grid, curves = pd.DataFrame(grid), pd.DataFrame(curves)
    best = grid.loc[grid["val_log_loss"].idxmin()]
    d, lam, n = int(best["max_depth"]), float(best["reg_lambda"]), int(best["best_rounds"])
    print(f"    -> chosen: max_depth={d}, reg_lambda={lam:g}, {n} trees "
          f"(val log loss {best['val_log_loss']:.5f}, val AP {best['val_avg_precision']:.4f})")

    m = booster(d, lam, n=n, early=False).fit(Xfit, yf)
    p = m.predict_proba(Xval)[:, 1]
    pr, rc, t = precision_recall_curve(yv, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    i = int(np.argmax(f))
    thr = float(t[i])
    print(f"    -> cut-off chosen on validation: P(crash) > {thr:.4f} (val F1 {f[i]:.4f}, "
          f"precision {pr[i]:.3f}, recall {rc[i]:.3f}; cut-off 0.5 gives F1 "
          f"{f1_score(yv, p >= 0.5, zero_division=0):.4f})")
    chosen = {"max_depth": d, "reg_lambda": lam, "n_trees": n, "learning_rate": LEARNING_RATE,
              "early_stopping_patience": PATIENCE, "threshold": round(thr, 5),
              "val_log_loss": round(float(best["val_log_loss"]), 5),
              "val_accuracy": round(float(best["val_accuracy"]), 5),
              "val_avg_precision": round(float(best["val_avg_precision"]), 5),
              "val_f1_at_threshold": round(float(f[i]), 5)}
    grid.round(6).to_csv(CLEAN / "xgb_tuning_grid.csv", index=False)
    curves.round(6).to_csv(CLEAN / "xgb_validation_curves.csv", index=False)
    pd.DataFrame([chosen]).to_csv(CLEAN / "xgb_chosen_settings.csv", index=False)
    return grid, curves, chosen


# ======================================================================
# RESULT FIGURES
# ======================================================================

def fig_grid(grid, chosen):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, (col, title, fmt) in zip(axes, (("val_accuracy", "Validation accuracy", "{:.2%}"),
                                            ("val_avg_precision", "Validation average precision", "{:.3f}"),
                                            ("best_rounds", "Trees kept by early stopping", "{:.0f}"))):
        pv = grid.pivot(index="max_depth", columns="reg_lambda", values=col)
        ax.imshow(pv.values, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(len(pv.columns)), [f"{v:g}" for v in pv.columns])
        ax.set_yticks(range(len(pv.index)), pv.index)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                v = pv.values[i, j]
                hi = v > np.nanpercentile(pv.values, 60)
                sel = pv.index[i] == chosen["max_depth"] and pv.columns[j] == chosen["reg_lambda"]
                ax.text(j, i, fmt.format(v) + ("\n(chosen)" if sel else ""), ha="center",
                        va="center", fontsize=10, color=SURFACE if hi else INK,
                        fontweight="bold" if sel else "normal")
        ax.set_xlabel("reg_lambda (L2 penalty on leaf weights)")
        ax.set_ylabel("max_depth")
        ax.set_title(title, fontsize=11.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("How validation performance changes across the two tuned settings",
                 fontsize=13, fontweight="bold", color=INK, y=1.05)
    save(fig, "xgb_fig_tuning_grid.png")


def fig_curves(curves, chosen):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, d in enumerate(DEPTHS):
        g = curves[(curves["max_depth"] == d) & (curves["reg_lambda"] == chosen["reg_lambda"])]
        a1.plot(g["round"], g["val_accuracy"] * 100, color=SLOT[i], lw=1.6, label=f"depth {d}")
        a2.plot(g["round"], g["val_log_loss"], color=SLOT[i], lw=1.6, label=f"depth {d}")
        a2.scatter([g["round"].iloc[-1]], [g["val_log_loss"].iloc[-1]], s=26, color=SLOT[i],
                   marker="x", zorder=4)
    for ax in (a1, a2):
        ax.axvline(chosen["n_trees"], color=INK_SOFT, lw=1)
        ax.set_xlabel("Boosting round (trees)")
        ax.legend(loc="lower right" if ax is a1 else "upper right")
        frame(ax)
    a1.set_ylabel("Validation accuracy at cut-off 0.5 (%)")
    a1.set_title(f"Validation accuracy as trees are added (lambda {chosen['reg_lambda']:g})",
                 fontsize=11.5)
    a2.set_ylabel("Validation log loss")
    lo = curves["val_log_loss"].min()
    a2.set_ylim(lo - 0.003, lo + 0.05)
    a2.set_title("Validation log loss; each line ends where early stopping halted it",
                 fontsize=11.5)
    save(fig, "xgb_fig_validation_curves.png")


def fig_importance(model, cols, n=12):
    gain = model.get_booster().get_score(importance_type="gain")
    s = pd.Series({c: gain.get(c, 0.0) for c in cols})
    s = s / s.sum()
    top = s.sort_values().tail(n)
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.barh([c.replace("_", " ") for c in top.index], top.values * 100, color=SLOT[3], height=0.68)
    ax.set_title("XGBoost feature importance (share of total gain)")
    ax.set_xlabel("Share of the total loss reduction from splits on this feature (%)")
    frame(ax, axis="x"); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    save(fig, "xgb_fig_importance.png")
    return s.sort_values(ascending=False)


# ======================================================================
# CONCEPT DIAGRAMS
# ======================================================================

def concept_objective():
    """XGBoost's regularised objective: optimal leaf weight w* = -G/(H+lambda)
    shrinks as lambda grows, and a split is kept only if its gain beats gamma."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    G, H = -12.0, 20.0
    lam = np.linspace(0, 100, 300)
    a1.plot(lam, -G / (H + lam), color=SLOT[3], lw=2.6)
    for l in (1, 10, 100):
        w = -G / (H + l)
        a1.scatter([l], [w], s=45, color=SIGNAL, zorder=4, edgecolor=SURFACE, linewidth=1.2)
        a1.annotate(f"λ = {l}: w* = {w:.2f}", xy=(l, w), xytext=(8, 6),
                    textcoords="offset points", fontsize=10, color=INK)
    a1.set_xlabel("λ, the L2 penalty on leaf weights")
    a1.set_ylabel("Optimal leaf weight  w* = −G / (H + λ)")
    a1.set_title("Larger λ shrinks every leaf's contribution", fontsize=11.5)
    frame(a1, axis="both")

    gains = np.array([0.4, 1.8, 0.9, 3.1, 0.2, 1.3])
    gamma = 1.0
    names = [f"split {i+1}" for i in range(len(gains))]
    cols = [SLOT[2] if g > gamma else "#c9d1da" for g in gains]
    a2.bar(names, gains, color=cols, width=0.62)
    a2.axhline(gamma, color=SIGNAL, lw=1.6)
    a2.text(len(gains) - 0.5, gamma + 0.08, "γ: price of one extra leaf", ha="right",
            color=SIGNAL, fontsize=10)
    a2.set_ylabel("Loss reduction (gain) from the split")
    a2.set_title("A split is kept only if its gain exceeds γ", fontsize=11.5)
    frame(a2)
    fig.suptitle("Objective = training loss + γ · (number of leaves) + ½ λ · "
                 "Σ (leaf weight)²", fontsize=12.5, color=INK, y=1.04)
    save(fig, "xgb_concept_objective.png")


def concept_early_stopping(curves, chosen):
    g = curves[(curves["max_depth"] == chosen["max_depth"]) &
               (curves["reg_lambda"] == chosen["reg_lambda"])]
    n = chosen["n_trees"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(g["round"], g["train_log_loss"], color=SLOT[0], lw=2, label="training set")
    ax.plot(g["round"], g["val_log_loss"], color=SIGNAL, lw=2, label="validation set")
    ax.axvline(n, color=INK, lw=1.4)
    ax.axvspan(n, g["round"].max(), color=GRID, alpha=0.5)
    ax.annotate(f"best validation score at {n} trees:\nthese are the trees kept",
                xy=(n, g["val_log_loss"].iloc[n - 1]), xytext=(-230, 50),
                textcoords="offset points", fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=1))
    ax.text(n + (g["round"].max() - n) / 2, g["train_log_loss"].iloc[0] * 0.98,
            f"{PATIENCE} more rounds\nwith no improvement\n→ training stops",
            ha="center", va="top", fontsize=9.5, color=INK_SOFT)
    lo = min(g["train_log_loss"].min(), g["val_log_loss"].min())
    ax.set_ylim(lo - 0.005, g["val_log_loss"].iloc[0] + 0.005)
    ax.set_xlabel("Boosting round (trees)")
    ax.set_ylabel("Log loss")
    ax.set_title("Early stopping: watch a validation set, stop when it stops improving")
    ax.legend(loc="lower left")
    frame(ax)
    save(fig, "xgb_concept_early_stopping.png")


# ======================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("XGBOOST  --  predicting a crash from structured attributes")
    print("=" * 72)

    before, feat = A.build_features()
    Xtr, Xte, ytr, yte, Xfit, Xval, yfit, yval = A.split(feat)
    Xtr.assign(label=ytr).head(400).to_csv(CLEAN / "xgb_train_sample.csv", index=False)
    Xte.assign(label=yte).head(400).to_csv(CLEAN / "xgb_test_sample.csv", index=False)

    grid, curves, chosen = tune(Xfit, yfit, Xval, yval)

    print("\n[4] FINAL MODEL: refit on the whole training set, scored once on test")
    model = booster(chosen["max_depth"], chosen["reg_lambda"], n=chosen["n_trees"],
                    early=False).fit(Xtr, to01(ytr))
    p_te = model.predict_proba(Xte)[:, 1]
    pred = np.where(p_te > chosen["threshold"], "Crash", "No crash")
    pred_05 = np.where(p_te >= 0.5, "Crash", "No crash")
    print(f"    test log loss {log_loss(to01(yte), p_te):.5f} | test average precision "
          f"{average_precision_score(to01(yte), p_te):.4f}")
    res = pd.DataFrame([
        A.metrics(f"XGBoost ({chosen['n_trees']} trees, depth {chosen['max_depth']}, "
                  f"lambda {chosen['reg_lambda']:g})", yte, pred),
        A.metrics("XGBoost at the default cut-off 0.5", yte, pred_05),
    ]).round(4)
    print(res.to_string(index=False))
    res.to_csv(CLEAN / "xgb_results.csv", index=False)

    print("\n[5] FIGURES")
    concept_objective()
    concept_early_stopping(curves, chosen)
    show = ["vehicle_age", "days_to_report", "overall_rating", "rollover_prob", "has_fcw",
            "seg_Electric", "seg_SUV", "seg_Sedan", "cmp_AIR BAGS", "cmp_ENGINE",
            "cmp_SERVICE BRAKES", "cmp_OTHER", "label"]
    A.table_png(before.drop(columns=["model_year", "n_recalls"]),
                f"BEFORE encoding: {len(before):,} labelled complaints, 'segment' and "
                "'component' are text, which XGBoost cannot use", "xgb_sample_before.png")
    A.table_png(feat[show], f"AFTER one-hot encoding: {feat.shape[1]-1} numeric columns "
                "(a subset shown), label in the last column", "xgb_sample_encoded.png")
    A.table_png(Xtr.assign(label=ytr)[show],
                f"TRAINING set: {len(Xtr):,} rows (75%); {len(Xval):,} of them form the "
                "early-stopping validation set", "xgb_sample_train.png")
    A.table_png(Xte.assign(label=yte)[show],
                f"TESTING set: {len(Xte):,} rows (25%), never used for fitting, tuning "
                "or early stopping", "xgb_sample_test.png")
    fig_grid(grid, chosen)
    fig_curves(curves, chosen)
    A.fig_confusion(yte, pred, f"XGBoost, {chosen['n_trees']} trees, depth "
                    f"{chosen['max_depth']}", "xgb_fig_confusion.png")
    imp = fig_importance(model, list(Xtr.columns))
    imp.round(5).rename("gain_share").to_csv(CLEAN / "xgb_feature_importance.csv")
    print("\n    top gain shares:", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(6).items()))
    print("done.")
