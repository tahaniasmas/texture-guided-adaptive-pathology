
import copy, datetime, json, math, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from config import *
import common
from tgse import dataset_utils as du
from tgse.backbones import EMB_DIMS
from tgse.texture_features import TEX_DIM


def display(x):
    print(x.to_string() if hasattr(x, "to_string") else x)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Peripherique :", DEVICE, "| modeles :", BACKBONES)
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
CACHE = Path(OUT_DIR)
FIG_DIR = CACHE / "figures"; FIG_DIR.mkdir(exist_ok=True)
OUT = CACHE / "tgse_model"

# ---------------- manifeste + features (produits par les etapes 1 et 2) ----------------
meta, MANIFEST_HASH = common.load_manifest()
N = len(meta)
ORGANS, TASKS = du.build_label_maps(meta)
TASK_QUALITY = {t: ("clean" if g.split_policy.iloc[0] in du.CLEAN_TEST_POLICIES else "exploratory") for t, g in meta.groupby("task")}
CACHE_META = common.cache_meta(MANIFEST_HASH, N)
FEAT_DIR = common.features_dir(MANIFEST_HASH, N)
if not common.features_complete(FEAT_DIR, N, BACKBONES):
    sys.exit("Features absentes ou incompletes pour BACKBONES = %s : lancez (ou relancez) 2_extract_features.py." % BACKBONES)
FE = {b: np.load(FEAT_DIR / f"{b}.npy", mmap_mode="r") for b in BACKBONES}
TEX, QC = np.load(FEAT_DIR / "tex.npy"), np.load(FEAT_DIR / "qc.npy")
OK = QC[:, 0] == 1
STAIN = json.loads((FEAT_DIR / "stain.json").read_text()) if (FEAT_DIR / "stain.json").exists() else None
print(f"{N} images | {int((~OK).sum())} illisibles exclues | organes : {ORGANS}")
print("Qualite du test par tache :", TASK_QUALITY)

idx_tr = np.where((meta.split == "train").values & OK)[0]
tex_mean = TEX[idx_tr].mean(0); tex_std = TEX[idx_tr].std(0) + 1e-6          # statistiques calculees sur le TRAIN uniquement
TEX_S = np.clip((TEX - tex_mean) / tex_std, -5, 5).astype(np.float32)

import platform, sklearn
ENV_VERSIONS = {"python": platform.python_version(), "torch": torch.__version__, "scikit-learn": sklearn.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "device": DEVICE}
DATASETS = [dict(key=k, path=str(v), used=bool(v)) for k, v in PATHS.items()]
DIAG_SUMMARY, OOD_RESULTS = {}, []


# ====================================================================================================
# Definitions d'entrainement
# ====================================================================================================
import copy
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from tgse.model_def import build_model
from tgse.evaluation import evaluate_outputs, tidy_results, summarize, compute_metrics
from tgse.calibration import softmax, fit_temperature, threshold_for_coverage, rejection_report, ece
from tgse.backbones import EMB_DIMS
from tgse.texture_features import TEX_DIM

OKMASK = OK.copy()


class Store:
    """Features gardees sur le CPU (float16) ; seuls les mini-batches sont envoyes sur le GPU."""
    def __init__(self, idx, ctx):
        idx = np.asarray(idx); self.idx = idx
        self.E = {k: torch.from_numpy(np.ascontiguousarray(FE[k][idx])) for k in FE}
        self.T = torch.from_numpy(np.ascontiguousarray(TEX_S[idx]))
        tmap = {t: i for i, t in enumerate(ctx["task_list"])}
        self.organ = torch.from_numpy(meta.domain.iloc[idx].map(ctx["organ_map"]).fillna(-1).astype(int).values)
        self.task_np = meta.task.values[idx]
        self.task_id = torch.from_numpy(pd.Series(self.task_np).map(tmap).fillna(-1).astype(int).values)
        self.y = torch.from_numpy(meta.label_id.values[idx].astype(int))
        self.source = meta.source.values[idx]
    def __len__(self):
        return len(self.idx)
    def batch(self, b, experts):
        embs = {k: self.E[k][b].to(DEVICE, non_blocking=True).float() for k in experts}
        return (embs, self.T[b].to(DEVICE).float(), self.organ[b].to(DEVICE), self.task_id[b].to(DEVICE), self.y[b].to(DEVICE))


def make_context(exclude_domains=()):
    organs = [o for o in ORGANS if o not in exclude_domains]
    tasks = {t: i for t, i in TASKS.items() if i["domain"] in organs}
    ctx = dict(organs=organs, tasks=tasks, task_list=list(tasks), organ_map={o: i for i, o in enumerate(organs)},
               excluded=list(exclude_domains))
    sel = meta.domain.isin(organs).values & OKMASK
    ctx["stores"] = {sp: Store(np.where(sel & (meta.split == sp).values)[0], ctx) for sp in ("train", "val", "test")}
    tr = ctx["stores"]["train"]
    cnt = torch.bincount(tr.organ, minlength=len(organs)).float().clamp(min=1)
    ctx["organ_cw"] = (cnt.sum() / (len(organs) * cnt)).to(DEVICE)               # poids calcules sur le TRAIN uniquement
    ctx["task_cw"] = {}
    for ti, t in enumerate(ctx["task_list"]):
        y = tr.y[tr.task_id == ti]; C = len(tasks[t]["classes"])
        c = torch.bincount(y, minlength=C).float().clamp(min=1); ctx["task_cw"][t] = (c.sum() / (C * c)).to(DEVICE)
    return ctx


def model_cfg(cfg, ctx):
    return dict(emb_dims={k: EMB_DIMS[k] for k in cfg["experts"]}, tex_dim=TEX_DIM, organs=ctx["organs"],
                task_classes={t: len(i["classes"]) for t, i in ctx["tasks"].items()}, d=D_MODEL, gate_mode=cfg["gate_mode"],
                dropout=DROPOUT, experts=cfg["experts"], fusion=cfg.get("fusion", "weighted"),
                texture_residual=bool(cfg.get("texture_residual", False)))


@torch.no_grad()
def collect_outputs(model, store, ctx, tex_mode=None, bs=4096):
    """Logits d'organe, logits de la tete de la tache propre a chaque echantillon, poids du gating.
    tex_mode : None | 'global' | 'within_task' (permutation des textures entre images : experience E10)."""
    model.eval(); N = len(store); T = store.T
    g = np.random.RandomState(123)
    if tex_mode == "global":
        T = T[torch.from_numpy(g.permutation(N))]
    elif tex_mode == "within_task":
        perm = np.arange(N)
        for ti in range(len(ctx["task_list"])):
            ii = np.where(store.task_id.numpy() == ti)[0]
            perm[ii] = ii[g.permutation(len(ii))]
        T = T[torch.from_numpy(perm)]
    fused, W, OL = [], [], []
    for i in range(0, N, bs):
        sl = slice(i, i + bs)
        embs = {k: store.E[k][sl].to(DEVICE).float() for k in model.expert_names}
        out = model(embs, T[sl].to(DEVICE).float())
        fused.append(out["fused"]); W.append(out["w"].cpu()); OL.append(out["dom_logits"].cpu())
    fused = torch.cat(fused); task_logits = {}
    for t in ctx["tasks"]:
        ii = np.where(store.task_np == t)[0]
        if len(ii):
            task_logits[t] = model.task_logits(fused[torch.from_numpy(ii).to(DEVICE)], t).cpu().numpy()
    return dict(organ_logits=torch.cat(OL).numpy(), task_logits=task_logits, W=torch.cat(W).numpy())


def evaluate_store(outs, store, ctx, T_organ=1.0, T_task=None, threshold=None):
    return evaluate_outputs(outs["organ_logits"], store.organ.numpy(), store.task_np, store.y.numpy(), outs["task_logits"],
                            ctx["tasks"], ctx["organs"], T_organ, T_task, threshold)


@torch.no_grad()
def val_score(model, store, ctx):
    """Score d'arret precoce rapide : macro-F1 moyen sur les taches (known-organ), sur la VALIDATION."""
    outs = collect_outputs(model, store, ctx); sc = []
    for t, lg in outs["task_logits"].items():
        ii = np.where(store.task_np == t)[0]
        sc.append(f1_score(store.y.numpy()[ii], lg.argmax(1), average="macro", zero_division=0))
    return float(np.mean(sc))


def train_one(cfg, seed, ctx):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = ctx["stores"]["train"], ctx["stores"]["val"]
    model = build_model(model_cfg(cfg, ctx)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    N = len(tr); best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for i in range(0, N, TRAIN_BATCH):
            b = perm[i:i + TRAIN_BATCH]
            embs, tex, organ, task_id, y = tr.batch(b, model.expert_names)
            out = model(embs, tex)
            loss = ORGAN_WEIGHT * F.cross_entropy(out["dom_logits"], organ, weight=ctx["organ_cw"], label_smoothing=0.05)
            for ti, t in enumerate(ctx["task_list"]):
                m = task_id == ti
                if bool(m.any()):
                    lg = model.task_logits(out["fused"][m], t)
                    loss = loss + TASK_WEIGHT * F.cross_entropy(lg, y[m], weight=ctx["task_cw"][t], label_smoothing=0.05) * m.float().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += float(loss) * len(b)
        sched.step()
        sc = val_score(model, va, ctx); hist.append(dict(epoch=ep, train_loss=tot / N, val_score=sc))
        if sc > best + 1e-6:
            best, best_state, best_ep, bad = sc, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, dict(val_score=best, best_epoch=best_ep, state={k: v.cpu() for k, v in best_state.items()}, hist=pd.DataFrame(hist))


CTX = make_context()
print("Contexte :", {sp: len(s) for sp, s in CTX["stores"].items()}, "| organes :", CTX["organs"])
print("Taches :", CTX["task_list"])


# ====================================================================================================
# Experiences
# ====================================================================================================
BOTH = list(BACKBONES)
EXPERIMENTS = {
    "E1_phikon_v2":                dict(experts=["phikon"],  gate_mode="none"),
    "E2_virchow2":                 dict(experts=["virchow"], gate_mode="none"),
    "E3_fusion_concat":            dict(experts=BOTH, gate_mode="none", fusion="concat"),
    "E3b_fusion_moyenne":          dict(experts=BOTH, gate_mode="none"),
    "E4_gating_embedding":         dict(experts=BOTH, gate_mode="emb"),
    "E5_gating_texture":           dict(experts=BOTH, gate_mode="tex"),
    "E6_gating_texture_embedding": dict(experts=BOTH, gate_mode="tex_emb"),
    "E7_texture_residual":         dict(experts=BOTH, gate_mode="tex_emb", texture_residual=True),
}
if RUN_E9:
    EXPERIMENTS["E9_gating_attention"] = dict(experts=BOTH, gate_mode="attn")
# configurations compatibles avec les modeles extraits (ex. BACKBONES = ["phikon"] -> seulement E1)
EXPERIMENTS = {k: v for k, v in EXPERIMENTS.items() if set(v["experts"]) <= set(BACKBONES)}
print("Experiences :", list(EXPERIMENTS))
USES_TEXTURE = lambda c: c["gate_mode"] in ("tex", "tex_emb", "attn") or c.get("texture_residual", False)

RUNS, ROWS, ORGAN_ROWS = {}, [], []
t0 = time.time()
for name, cfg in EXPERIMENTS.items():
    for seed in SEEDS:
        model, info = train_one(cfg, seed, CTX)
        RUNS[(name, seed)] = info
        te = CTX["stores"]["test"]
        variants = [(name, None)]
        if USES_TEXTURE(cfg):                                              # E10 : permutation des textures au test
            variants += [(name + " [texture permutee globale]", "global"), (name + " [texture permutee par tache]", "within_task")]
        for vname, tmode in variants:
            res = evaluate_store(collect_outputs(model, te, CTX, tex_mode=tmode), te, CTX)
            ROWS += tidy_results(res, vname, seed, "known") + tidy_results(res, vname, seed, "e2e")
            ORGAN_ROWS.append(dict(config=vname, seed=seed, **res["organ"]))
        print(f"{name:30s} graine {seed} | val={info['val_score']:.4f} (epoque {info['best_epoch']}) | {time.time() - t0:.0f}s")

RESULTS = pd.DataFrame(ROWS)
RESULTS["test_independence"] = RESULTS.task.map(TASK_QUALITY)
ORGAN_RESULTS = pd.DataFrame(ORGAN_ROWS)
RESULTS.to_csv(CACHE / "results_all.csv", index=False); ORGAN_RESULTS.to_csv(CACHE / "results_organ.csv", index=False)
print("\nResultats enregistres :", CACHE / "results_all.csv")


# ====================================================================================================
# Resultats, selection sur validation, calibration
# ====================================================================================================
SHOW = ["macro_f1", "bal_acc", "auc", "pr_auc", "acc"]
def table(df, mode, indep):
    d = df[(df["mode"] == mode) & (df.test_independence == indep)]
    t = summarize(d, by=("config",), metrics=SHOW)
    return t.sort_values(("macro_f1", "mean"), ascending=False) if len(t) else t

print("=== KNOWN-ORGAN (tete d'organe fournie) - taches a test INDEPENDANT, moyenne sur taches puis sur 5 graines ===")
display(table(RESULTS, "known", "clean"))
print("\n=== END-TO-END (organe predit, puis tete correspondante ; une erreur de routage compte comme une erreur) ===")
display(table(RESULTS, "e2e", "clean"))
if (RESULTS.test_independence == "exploratory").any():
    print("\n=== Taches EXPLORATOIRES (split aleatoire sans identifiant : optimistes, NE PAS rapporter comme resultat principal) ===")
    display(table(RESULTS, "known", "exploratory"))
print("\n=== Identification de l'organe (test) ===")
display(ORGAN_RESULTS.groupby("config")[["acc", "bal_acc", "macro_f1"]].agg(["mean", "std"]).round(4))
print("\n=== Macro-F1 known-organ par tache (moyenne sur les graines ; configurations sans permutation) ===")
display(RESULTS[(RESULTS["mode"] == "known") & (~RESULTS.config.str.contains(r"\["))].groupby(["config", "task"])["macro_f1"].mean().unstack().round(3))

# ---------------- Selection du modele final : VALIDATION uniquement ----------------
_cands = [k for k in EXPERIMENTS if k.startswith(FINAL_CONFIG)]
if _cands:
    final_name = _cands[0]
else:                                   # FINAL_CONFIG indisponible avec ces modeles : meilleure config sur la VALIDATION
    final_name = max(EXPERIMENTS, key=lambda n: np.mean([RUNS[(n, s)]["val_score"] for s in SEEDS]))
    print(f"FINAL_CONFIG='{FINAL_CONFIG}' indisponible avec BACKBONES={BACKBONES} : on exporte '{final_name}' (meilleure validation).")
vt = pd.DataFrame([dict(config=n, val_macro_f1_mean=np.mean([RUNS[(n, s)]["val_score"] for s in SEEDS]),
                        val_macro_f1_std=np.std([RUNS[(n, s)]["val_score"] for s in SEEDS])) for n in EXPERIMENTS])
print("\n=== Score de VALIDATION par configuration (aide a la decision ; le test n'est jamais utilise pour choisir) ===")
display(vt.sort_values("val_macro_f1_mean", ascending=False).round(4))
best_seed = max(SEEDS, key=lambda s: (RUNS[(final_name, s)]["val_score"], -s))
print(f"Modele exporte : {final_name}, graine {best_seed} (meilleure sur la VALIDATION).")
if vt.set_index("config").val_macro_f1_mean.idxmax() != final_name:
    print("ATTENTION : une autre configuration a un meilleur score de validation ; justifiez ce choix (architecture decidee a priori) ou changez FINAL_CONFIG.")

final_model = build_model(model_cfg(EXPERIMENTS[final_name], CTX)).to(DEVICE)
final_model.load_state_dict({k: v.to(DEVICE) for k, v in RUNS[(final_name, best_seed)]["state"].items()}); final_model.eval()
VA, TE = CTX["stores"]["val"], CTX["stores"]["test"]

# ---------------- Calibration (temperature) et seuil de rejet : calcules sur la VALIDATION ----------------
va_out = collect_outputs(final_model, VA, CTX)
T_ORGAN = fit_temperature(va_out["organ_logits"], VA.organ.numpy())
T_TASK = {t: fit_temperature(lg, VA.y.numpy()[np.where(VA.task_np == t)[0]]) for t, lg in va_out["task_logits"].items()}
conf_val = softmax(va_out["organ_logits"], T_ORGAN).max(1)
DOMAIN_THRESHOLD = threshold_for_coverage(conf_val, COVERAGE_TARGET)
print(f"\nTemperature organe = {T_ORGAN:.3f} | temperatures taches = { {t: round(v, 2) for t, v in T_TASK.items()} }")
print(f"Seuil de confiance d'organe = {DOMAIN_THRESHOLD:.3f} (accepte {COVERAGE_TARGET:.0%} de la validation in-distribution ; "
      "protocole fixe a l'avance, pas de valeur arbitraire 0.5/0.7). NB : la validation de NCT-CRC et des taches exploratoires est optimiste.")

te_out = collect_outputs(final_model, TE, CTX)
RES_RAW = evaluate_store(te_out, TE, CTX)
RES_CAL = evaluate_store(te_out, TE, CTX, T_ORGAN, T_TASK, DOMAIN_THRESHOLD)
rows = []
for t in CTX["task_list"]:
    if t not in RES_CAL["known"]:
        continue
    k, e = RES_CAL["known"][t], RES_CAL["e2e"][t]
    rows.append(dict(tache=t, test=TASK_QUALITY[t], n=k["n"], **{m: round(k[m], 4) for m in ["acc", "macro_f1", "bal_acc", "precision", "recall", "specificity", "auc", "pr_auc", "brier"]},
                     ece_avant=round(RES_RAW["known"][t]["ece"], 4), ece_apres=round(k["ece"], 4)))
FINAL_KNOWN = pd.DataFrame(rows)
print("\n=== MODELE FINAL - known-organ (probabilites calibrees) ===")
display(FINAL_KNOWN)
FINAL_E2E = pd.DataFrame([dict(tache=t, test=TASK_QUALITY[t], **{m: round(v, 4) for m, v in e.items() if m != "n"}) for t, e in RES_CAL["e2e"].items()])
print("=== MODELE FINAL - end-to-end (avec seuil de rejet : coverage = part acceptee, selective_acc = precision sur les acceptes) ===")
display(FINAL_E2E)
print("Organe :", {k: round(v, 4) for k, v in RES_CAL["organ"].items()})
print("Ne presentez PAS la performance known-organ comme la performance finale du systeme automatique : citez l'end-to-end.")


# ====================================================================================================
# Figures
# ====================================================================================================
from sklearn.metrics import roc_curve
base = RESULTS[(RESULTS["mode"] == "known") & (RESULTS.test_independence == "clean")]
ps = base.groupby(["config", "seed"])["macro_f1"].mean().reset_index()
agg = ps.groupby("config")["macro_f1"].agg(["mean", "std"]).reindex([c for c in ps.config.unique()])
fig, ax = plt.subplots(figsize=(11, 4.5))
cols = ["#bbb" if "[" in c else "#2a6fbb" for c in agg.index]
ax.bar(range(len(agg)), agg["mean"], yerr=agg["std"].fillna(0), color=cols, capsize=3)
ax.set_xticks(range(len(agg))); ax.set_xticklabels(agg.index, rotation=55, ha="right", fontsize=7); ax.set_ylabel("macro-F1 (known-organ, taches propres)")
ax.set_title("Ablations (moyenne +- ecart-type sur les graines ; gris = texture permutee au test)"); plt.tight_layout()
plt.savefig(FIG_DIR / "ablation_macro_f1.png", dpi=130); plt.close()

tasks_plot = [t for t in CTX["task_list"] if t in RES_CAL["confusion"]]
cols_n = 3; rows_n = int(np.ceil((len(tasks_plot) + 1) / cols_n))
fig, axes = plt.subplots(rows_n, cols_n, figsize=(5 * cols_n, 4.3 * rows_n)); axes = np.atleast_1d(axes).ravel()
for ax, name in zip(axes, ["organ"] + tasks_plot):
    cm = RES_CAL["confusion"][name].values.astype(float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labs = list(RES_CAL["confusion"][name].index)
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues"); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=7); ax.set_title(("Identification de l'organe" if name == "organ" else name), fontsize=9)
for ax in axes[len(tasks_plot) + 1:]:
    ax.axis("off")
plt.tight_layout(); plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=130); plt.close()

fig, axes = plt.subplots(rows_n, cols_n, figsize=(5 * cols_n, 4 * rows_n)); axes = np.atleast_1d(axes).ravel()
for ax, t in zip(axes, tasks_plot):
    ii = np.where(TE.task_np == t)[0]; p = softmax(te_out["task_logits"][t], T_TASK.get(t, 1.0)); y = TE.y.numpy()[ii]
    classes_t = CTX["tasks"][t]["classes"]
    for c in ([1] if len(classes_t) == 2 else range(len(classes_t))):
        if (y == c).any() and (y != c).any():
            fpr, tpr, _ = roc_curve(y == c, p[:, c]); ax.plot(fpr, tpr, label=classes_t[c], lw=1)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_title(f"ROC {t}", fontsize=9); ax.set_xlabel("1 - specificite"); ax.set_ylabel("sensibilite")
    ax.legend(fontsize=6)
for ax in axes[len(tasks_plot):]:
    ax.axis("off")
plt.tight_layout(); plt.savefig(FIG_DIR / "roc_curves.png", dpi=130); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for s in SEEDS:
    h = RUNS[(final_name, s)]["hist"]
    axes[0].plot(h.epoch, h.train_loss, label=f"graine {s}"); axes[1].plot(h.epoch, h.val_score, label=f"graine {s}")
axes[0].set_title("Perte d'entrainement"); axes[1].set_title("Validation : macro-F1 moyen (known-organ)")
for a in axes:
    a.set_xlabel("epoque"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG_DIR / "learning_curves.png", dpi=130); plt.close()

src = RESULTS[(RESULTS["mode"] == "known") & (~RESULTS.config.str.contains(r"\["))].copy()
src["source"] = src.task.map(meta.drop_duplicates("task").set_index("task").source)
print("=== Macro-F1 par SOURCE (known-organ, moyenne sur taches et graines) ===")
display(src.groupby(["source", "config"])["macro_f1"].mean().unstack().round(3))

# ---- resume du gating (poids moyens des experts par organe, test) ----
W = te_out["W"]; organ_names = np.array(CTX["organs"])[TE.organ.numpy()]
GATE_TABLE = pd.DataFrame(W, columns=final_model.expert_names).groupby(organ_names).mean().round(3)
GATE_SUMMARY = GATE_TABLE.to_dict()
print("\nPoids moyens du gating par organe (test) :"); display(GATE_TABLE)


# ====================================================================================================
# Export
# ====================================================================================================
def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return to_py(o.to_dict(orient="records"))
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(exist_ok=True); (OUT / "predictions").mkdir(exist_ok=True)


def variant_key(cname):
    ex = EXPERIMENTS[cname]["experts"]
    return ex[0] if len(ex) == 1 else "ensemble"          # 'phikon' | 'virchow' | 'ensemble'


# ---- Variantes exportables : ensemble (modele final), Phikon-v2 seul (E1), Virchow2 seul (E2) ----
# Chacune : meilleure graine sur la VALIDATION, calibration (temperatures + seuil de rejet) propre, predictions de test sauvegardees
# (utilisees par 6_compare_models.py pour l'etude comparative).
VARIANTS = {}
for cname in [final_name, "E1_phikon_v2", "E2_virchow2"]:
    if cname not in EXPERIMENTS or variant_key(cname) in VARIANTS:
        continue
    vkey = variant_key(cname)
    vseed = max(SEEDS, key=lambda s: (RUNS[(cname, s)]["val_score"], -s))
    vm = build_model(model_cfg(EXPERIMENTS[cname], CTX)).to(DEVICE)
    vm.load_state_dict({k: v.to(DEVICE) for k, v in RUNS[(cname, vseed)]["state"].items()}); vm.eval()
    vo = collect_outputs(vm, VA, CTX)
    vT_o = fit_temperature(vo["organ_logits"], VA.organ.numpy())
    vT_t = {t: fit_temperature(lg, VA.y.numpy()[np.where(VA.task_np == t)[0]]) for t, lg in vo["task_logits"].items()}
    vthr = threshold_for_coverage(softmax(vo["organ_logits"], vT_o).max(1), COVERAGE_TARGET)
    vte = collect_outputs(vm, TE, CTX)
    vres = evaluate_store(vte, TE, CTX, vT_o, vT_t, vthr)
    torch.save({k: v.cpu() for k, v in vm.state_dict().items()}, OUT / "models" / f"{vkey}.pt")
    np.savez_compressed(OUT / "predictions" / f"{vkey}_test.npz", idx=TE.idx, organ_probs=softmax(vte["organ_logits"], vT_o),
                        task_names=TE.task_np.astype(str), y=TE.y.numpy(), organ_id=TE.organ.numpy(),
                        source=np.asarray(TE.source).astype(str),
                        **{f"probs__{t}": softmax(lg, vT_t.get(t, 1.0)) for t, lg in vte["task_logits"].items()})
    VARIANTS[vkey] = dict(config=cname, seed=int(vseed), experts=list(vm.expert_names), T_organ=float(vT_o),
                          T_task={t: float(v) for t, v in vT_t.items()}, threshold=float(vthr), res=vres)
    print(f"Variante exportee '{vkey}' = {cname}, graine {vseed} (choisie sur la validation)")

config = dict(
    version=3, selection_protocol="seed and configuration chosen on validation only",
    organs=CTX["organs"], tasks=CTX["tasks"], domains=CTX["organs"], classes={t: i["classes"] for t, i in CTX["tasks"].items()},
    tex_dim=int(TEX_DIM), tex_mean=[float(x) for x in tex_mean], tex_std=[float(x) for x in tex_std],
    preprocess=dict(img_size=IMG_SIZE, version=CACHE_META["preprocessing_version"], stain=STAIN),
    backbones={"phikon": "owkin/phikon-v2", "virchow": "paige-ai/Virchow2"},
    task_test_independence=TASK_QUALITY,
    default_model="ensemble" if "ensemble" in VARIANTS else next(iter(VARIANTS)),
    models={k: dict(file=f"models/{k}.pt", source_config=v["config"], seed=v["seed"], experts=v["experts"],
                    emb_dims={e: EMB_DIMS[e] for e in v["experts"]}, model_cfg=model_cfg(EXPERIMENTS[v["config"]], CTX),
                    calibration=dict(T_organ=v["T_organ"], T_task=v["T_task"], domain_threshold=v["threshold"],
                                     coverage_target=COVERAGE_TARGET,
                                     threshold_protocol="quantile of calibrated organ confidence on in-distribution validation samples"))
            for k, v in VARIANTS.items()},
    notes="Poids du gating + tetes uniquement ; les backbones sont telecharges depuis Hugging Face (token + licences). Recherche, non clinique.")
(OUT / "config.json").write_text(json.dumps(to_py(config), indent=2, ensure_ascii=False))

experiment_metadata = dict(
    seeds=SEEDS, split_seed=SPLIT_SEED, backbones=["phikon-v2", "virchow2"], image_size=IMG_SIZE, batch_size=TRAIN_BATCH,
    extract_batch=EXTRACT_BATCH, optimizer="AdamW", learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, epochs=EPOCHS,
    patience=PATIENCE, scheduler="CosineAnnealingLR", dropout=DROPOUT, d_model=D_MODEL, organ_weight=ORGAN_WEIGHT,
    task_weight=TASK_WEIGHT, caps=dict(train=MAX_TRAIN_PER_CLASS, val=MAX_VAL_PER_CLASS, test=MAX_TEST_PER_CLASS),
    min_per_class=MIN_PER_CLASS, nct_variant=NCT_VARIANT, stain_norm=STAIN_NORM, quick_run=QUICK_RUN,
    experiments={k: v for k, v in EXPERIMENTS.items()}, run_e8=RUN_E8,
    datasets=[{k: (v if not callable(v) else v.__name__) for k, v in d.items()} for d in DATASETS])
metadata = dict(
    created_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"), library_versions=ENV_VERSIONS,
    manifest_hash=MANIFEST_HASH, cache_metadata=CACHE_META, experiment_metadata=experiment_metadata,
    split_counts=meta.groupby(["task", "source", "split"]).size().reset_index(name="n"),
    split_policies={t: g.split_policy.iloc[0] for t, g in meta.groupby("task")},
    label_semantics="les classes de taches differentes ne sont jamais fusionnees ; une tete par tache",
    pretraining_overlap_warning="Phikon-v2 est pre-entraine sur des donnees publiques incluant TCGA/CPTAC : tout test sur ces cohortes n'est pas "
                                "automatiquement independant du pre-entrainement ; a declarer.")
(OUT / "metadata.json").write_text(json.dumps(to_py(metadata), indent=2, ensure_ascii=False))

metrics = dict(
    final_model=dict(config=final_name, seed=int(best_seed), known_organ=FINAL_KNOWN, end_to_end=FINAL_E2E,
                     organ=RES_CAL["organ"], calibration=dict(T_organ=T_ORGAN, T_task=T_TASK, threshold=DOMAIN_THRESHOLD)),
    variants={k: dict(config=v["config"], seed=v["seed"], known_organ=v["res"]["known"], end_to_end=v["res"]["e2e"], organ=v["res"]["organ"])
              for k, v in VARIANTS.items()},
    ablation_known_clean=summarize(RESULTS[(RESULTS["mode"] == "known") & (RESULTS.test_independence == "clean")], by=("config",)).reset_index().astype(str).to_dict(orient="records"),
    organ_identification=ORGAN_RESULTS.groupby("config")[["acc", "bal_acc", "macro_f1"]].mean().round(4).reset_index(),
    diagnostics=DIAG_SUMMARY, gate_weights_by_organ=GATE_SUMMARY if "GATE_SUMMARY" in globals() else None,
    ood_holdout=OOD_RESULTS)
(OUT / "metrics.json").write_text(json.dumps(to_py(metrics), indent=2, ensure_ascii=False))

shutil.copytree(str(Path(__file__).parent / "tgse"), OUT / "tgse", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy(str(Path(__file__).parent / "app.py"), OUT / "app.py")
(OUT / "requirements.txt").write_text("torch\ntimm\ntransformers\nhuggingface_hub\nscikit-image\nopencv-python-headless\npillow\nnumpy\nscipy\nscikit-learn\ngradio\n")
if (CACHE / "figures").exists():
    shutil.copytree(CACHE / "figures", OUT / "figures", dirs_exist_ok=True)
print("Modele exporte :", OUT)
print("Pour tester dans le navigateur : python 4_demo.py")
print(sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
