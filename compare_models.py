import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config as C
from tgse.evaluation import compute_metrics

B = 1000
LABELS = {"phikon": "Phikon-v2", "virchow": "Virchow2", "ensemble": "Ensemble (gating)"}


def macro_f1(y, pred, n_cls):
    cm = np.bincount(y * n_cls + pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    present = (cm.sum(0) + cm.sum(1)) > 0
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f1[present].mean())


def main():
    out_dir = Path(C.OUT_DIR); bundle = out_dir / "tgse_model"; pdir = bundle / "predictions"
    files = sorted(pdir.glob("*_test.npz"))
    if len(files) < 2:
        sys.exit("Il faut au moins deux modeles exportes dans outputs/tgse_model/predictions : lancez 3_train.py (derniere version) "
                 "avec BACKBONES = ['phikon', 'virchow'].")
    P = {
        f.name[:-len("_test.npz")]: dict(np.load(f, allow_pickle=True))
        for f in files
    }
    models = [m for m in ("phikon", "virchow", "ensemble") if m in P]
    ref = P[models[0]]
    for m in models[1:]:
        assert (P[m]["idx"] == ref["idx"]).all(), f"{m} : l'ordre des images de test differe"
    cfg = json.loads((bundle / "config.json").read_text())
    quality = cfg.get("task_test_independence", {}); tasks_cfg = cfg["tasks"]
    task_names = ref["task_names"]; y_all = ref["y"]; organ_id = ref["organ_id"]
    organs = cfg["organs"]; rng = np.random.RandomState(0)
    tasks = [t for t in tasks_cfg if f"probs__{t}" in ref]

    rows, boot = [], {}
    for t in tasks:
        ii = np.where(task_names == t)[0]; y = y_all[ii].astype(int); n_cls = len(tasks_cfg[t]["classes"]); n = len(y)
        preds = {m: P[m][f"probs__{t}"].argmax(1) for m in models}
        vals = np.zeros((B, len(models)))
        for b in range(B):
            r = rng.randint(0, n, n)
            vals[b] = [macro_f1(y[r], preds[m][r], n_cls) for m in models]
        boot[t] = vals
        organ_ok = {m: (P[m]["organ_probs"][ii].argmax(1) == organ_id[ii]) for m in models}
        for k, m in enumerate(models):
            mt = compute_metrics(y, P[m][f"probs__{t}"])
            lo, hi = np.percentile(vals[:, k], [2.5, 97.5])
            rows.append(dict(task=t, test=quality.get(t, "?"), model=m, n=n, macro_f1=mt["macro_f1"], f1_lo=lo, f1_hi=hi, bal_acc=mt["bal_acc"],
                             acc=mt["acc"], auc=mt["auc"], ece=mt["ece"], brier=mt["brier"],
                             routing_acc=float(organ_ok[m].mean()), e2e_acc=float((organ_ok[m] & (preds[m] == y)).mean())))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("=== Metriques par tache et par modele (probabilites calibrees ; IC 95 % bootstrap sur les images de test) ===")
    print(R.round(3).to_string(index=False))

    clean = [t for t in tasks if quality.get(t) == "clean"]
    pair_rows = []
    for A, Bm in combinations(models, 2):
        ka, kb = models.index(A), models.index(Bm)
        for t in tasks:
            ii = np.where(task_names == t)[0]; y = y_all[ii].astype(int)
            pa, pb = P[A][f"probs__{t}"].argmax(1), P[Bm][f"probs__{t}"].argmax(1)
            d = boot[t][:, kb] - boot[t][:, ka]
            b_, c_ = int(((pa == y) & (pb != y)).sum()), int(((pa != y) & (pb == y)).sum())
            p = binomtest(min(b_, c_), b_ + c_, 0.5).pvalue if (b_ + c_) > 0 else 1.0
            pair_rows.append(dict(pair=f"{Bm} - {A}", task=t, test=quality.get(t, "?"), diff_macro_f1=float(R[(R.task == t) & (R.model == Bm)].macro_f1.iloc[0]
                                  - R[(R.task == t) & (R.model == A)].macro_f1.iloc[0]), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                                  A_ok_B_wrong=b_, A_wrong_B_ok=c_, mcnemar_p=p))
        if clean:                                            # moyenne sur les taches a test independant
            dm = np.mean([boot[t][:, kb] - boot[t][:, ka] for t in clean], axis=0)
            point = np.mean([R[(R.task == t) & (R.model == Bm)].macro_f1.iloc[0] - R[(R.task == t) & (R.model == A)].macro_f1.iloc[0] for t in clean])
            pair_rows.append(dict(pair=f"{Bm} - {A}", task="MOYENNE (taches independantes)", test="clean", diff_macro_f1=float(point),
                                  lo=np.percentile(dm, 2.5), hi=np.percentile(dm, 97.5), A_ok_B_wrong=np.nan, A_wrong_B_ok=np.nan, mcnemar_p=np.nan))
    PR = pd.DataFrame(pair_rows)
    print("\n=== Differences appariees de macro-F1 (modele B - modele A) : IC 95 % bootstrap ; McNemar sur l'exactitude ===")
    print("Un IC qui contient 0 = pas de difference demontree sur ces images de test.")
    print(PR.round(4).to_string(index=False))

    seeds_tab = None
    rf = out_dir / "results_all.csv"
    if rf.exists():
        RS = pd.read_csv(rf); RS = RS[(RS["mode"] == "known") & (~RS.config.astype(str).str.contains(r"\["))]
        want = [c for c in RS.config.unique() if c.startswith(("E1_", "E2_", "E3_", "E4_", "E5_", "E6_", "E7_", "E9_"))]
        seeds_tab = RS[RS.config.isin(want)].groupby(["config", "task"])["macro_f1"].agg(["mean", "std"]).round(4).reset_index()
        print("\n=== Macro-F1 (organe fourni) : moyenne +- ecart-type sur les graines (initialisation seulement ; split fixe) ===")
        print(seeds_tab.pivot(index="task", columns="config", values="mean").to_string())
        for ca, cb in [("E1_phikon_v2", "E2_virchow2")]:
            if ca in RS.config.values and cb in RS.config.values:
                pv = RS[RS.config.isin([ca, cb])].pivot_table(index=["task", "seed"], columns="config", values="macro_f1").dropna().reset_index()
                pv["diff"] = pv[cb] - pv[ca]
                s = pv.groupby("task")["diff"].agg(diff_moyenne="mean", graines_ou_B_gagne=lambda x: int((x > 0).sum()), n_graines="count").round(4)
                print(f"\n=== {cb} - {ca} par graine ===")
                print(s.to_string())

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(tasks)), 4.6)); w = 0.8 / len(models)
    for k, m in enumerate(models):
        d = R[R.model == m].set_index("task").loc[tasks]
        ax.bar(np.arange(len(tasks)) + k * w, d.macro_f1, w, yerr=[d.macro_f1 - d.f1_lo, d.f1_hi - d.macro_f1], capsize=2, label=LABELS.get(m, m))
    ax.set_xticks(np.arange(len(tasks)) + w * (len(models) - 1) / 2)
    ax.set_xticklabels([t + ("*" if quality.get(t) != "clean" else "") for t in tasks], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("macro-F1 (test, IC 95 % bootstrap)"); ax.legend(); ax.set_title("Comparaison des modeles par tache (* = tache exploratoire)")
    plt.tight_layout(); fig_dir = out_dir / "figures"; fig_dir.mkdir(exist_ok=True); plt.savefig(fig_dir / "comparaison_modeles.png", dpi=140); plt.close()

    R.to_csv(out_dir / "comparison_tasks.csv", index=False); PR.to_csv(out_dir / "comparison_pairs.csv", index=False)
    (out_dir / "comparison.json").write_text(json.dumps(dict(models=models, per_task=R.to_dict(orient="records"), pairs=PR.replace({np.nan: None}).to_dict(orient="records"),
                                                              seeds=None if seeds_tab is None else seeds_tab.to_dict(orient="records")),
                                                         indent=1, ensure_ascii=False, default=float))
    print("\nFichiers : outputs/comparison_tasks.csv, comparison_pairs.csv, comparison.json, figures/comparaison_modeles.png")


if __name__ == "__main__":
    main()
