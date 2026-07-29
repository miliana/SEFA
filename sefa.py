#!/usr/bin/env python
"""
sefa.py — Semantic Embedding Feature Augmentation, reference implementation.

A single self-contained file that demonstrates the complete SEFA method on
**synthetic data**, so the algorithm can be read, run and checked without
access to the participant-level cohort.

    python sefa.py

===============================================================================
THE DATA HERE IS SYNTHETIC. THE NUMBERS THIS PRINTS ARE NOT THE PAPER'S RESULTS
===============================================================================
`make_synthetic_cohort()` draws from distributions chosen to resemble the real
study in shape only -- sample size, class balance, feature counts, and a
planted signal in a handful of metabolites. It reproduces the *pipeline*, not
the findings. Any accuracy printed below is a property of the simulation.

What SEFA does
--------------
A targeted metabolomics panel gives one abundance per metabolite per sample.
SEFA adds a second view of the same panel: each metabolite also has a textual
description (HMDB), which a language model turns into a dense vector. Those
per-metabolite vectors are combined into a per-sample vector, weighted by that
sample's measured abundances, so a sample's embedding is pulled toward the
semantic neighbourhood of whichever metabolites are abundant in it.

    per-sample embedding  =  sum_j  w_ij * e_j
    w_ij                  =  abundance of metabolite j in sample i,
                             non-negative and normalised to sum to 1

The classifier then sees three blocks side by side:

    [ clinical | measured metabolites | abundance-weighted embedding ]
    [    11    |         149          |          768                ]  = 928

and an L1-penalised logistic regression selects a compact signature from all
three. The ablation at the end fits the same pipeline on each block in turn,
which is the comparison that tells you whether the embedding block is earning
its place.

Embeddings from text
--------------------
`embed_texts()` has two backends:

  * **transformers** (what the study used). Set `--model` to the checkpoint you
    intend, e.g. a MedBERT variant. Mean-pools the last hidden state over
    non-padding tokens.
  * **TF-IDF + truncated SVD** fallback, used automatically when transformers
    or torch is unavailable. Deterministic, no download, and adequate for
    exercising the pipeline -- but it is a bag-of-words projection, not a
    contextual language model. Do not report results from the fallback as SEFA.

Which backend ran is printed and returned, so it can never be silently
confused.

A property worth knowing before interpreting the ablation
---------------------------------------------------------
The abundance-weighted embedding is a *linear* map of the metabolite block:

    emb = normalise_rows(X_met) @ E

Without the row normalisation it is exactly `X_met @ E`, and each embedding
dimension is then a fixed linear combination of the measured abundances. On
synthetic data, regressing each embedding dimension on the 149 metabolites
gives R^2 ~ 0.995-1.000. The consequence is structural, not incidental: a
*linear* classifier handed both blocks cannot extract anything from the
embedding that it could not already reach through the metabolites. Only the
row normalisation -- a compositional transform -- contributes anything new,
and it contributes very little.

This is why the ablation below typically shows SEFA level with
`clinical + metabolites` regardless of where the signal is planted. It is the
expected behaviour of the construction, not a failure of the simulation. The
embedding block is therefore best motivated by something other than added
predictive information at fixed feature set, for example: transferring to
metabolites present in the text corpus but absent from the assay, grouping
correlated features for structured regularisation, or supplying the semantic
neighbourhoods used for pathway interpretation. If the manuscript claims the
embedding improves discrimination, that claim needs the ablation to show it on
the real data -- run `--no-ablation` off and compare the two lines.

License: MIT
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- study constants, matching the real cohort's shape ----------------------
N_SAMPLES = 800
N_METABOLITES = 149
N_CLINICAL = 11
EMB_DIM = 768
TEST_FRACTION = 0.20
MAX_FEATURES = 24
CANCER_PREVALENCE = 0.7325        # 586 / 800
SEED_SELECT, SEED_CLF = 0, 42


def _l1_logistic(C, seed):
    """L1 logistic regression, spelled the way the installed sklearn wants.

    scikit-learn 1.8 deprecated `penalty=` in favour of `l1_ratio=`; earlier
    versions do not accept `l1_ratio` with liblinear. Choosing by version
    keeps the file warning-free on both rather than pinning the reader to one.
    """
    from sklearn import __version__ as skl
    major, minor = (int(v) for v in skl.split(".")[:2])
    kw = (dict(l1_ratio=1.0) if (major, minor) >= (1, 8)
          else dict(penalty="l1"))
    return LogisticRegression(solver="liblinear", C=C, max_iter=2000,
                              random_state=seed, **kw)


# ===========================================================================
# 1.  SYNTHETIC COHORT
# ===========================================================================
CLINICAL_COLS = ["age", "sex", "race", "height", "weight", "bmi",
                 "smoking_ever", "smoking_former", "smoking_current",
                 "pack_years", "assay_batch"]

# A small vocabulary used to compose plausible metabolite descriptions. The
# point is that chemically related metabolites share wording, so a text model
# places them near each other -- which is the property SEFA exploits.
_FAMILIES = {
    "acylcarnitine": ("fatty acid transport into the mitochondrion",
                      "beta-oxidation", "carnitine shuttle", "energy metabolism"),
    "amino acid": ("protein biosynthesis", "nitrogen balance",
                   "urea cycle", "one-carbon metabolism"),
    "biogenic amine": ("neurotransmitter precursor", "polyamine biosynthesis",
                       "methylation", "gut microbial metabolism"),
    "phospholipid": ("membrane structure", "lipid signalling",
                     "glycerophospholipid metabolism", "surfactant"),
    "organic acid": ("citric acid cycle", "glycolysis",
                     "anaplerosis", "redox balance"),
    "sugar": ("glycolysis", "pentose phosphate pathway",
              "glycosylation", "energy storage"),
}


def make_metabolite_texts(n=N_METABOLITES, seed=0):
    """Synthetic HMDB-style descriptions, one per metabolite.

    Metabolites are assigned to chemical families with shared vocabulary, so
    the resulting embeddings have real structure for the pipeline to use
    rather than being noise.
    """
    rng = np.random.default_rng(seed)
    fams = list(_FAMILIES)
    names, texts, family = [], [], []
    for i in range(n):
        fam = fams[i % len(fams)]
        terms = _FAMILIES[fam]
        picked = rng.choice(terms, size=2, replace=False)
        names.append(f"{fam.replace(' ', '_')}_{i:03d}")
        texts.append(
            f"{names[-1]} is a {fam} found in human plasma. "
            f"It participates in {picked[0]} and is associated with "
            f"{picked[1]}. Altered circulating levels have been reported in "
            f"metabolic and inflammatory conditions.")
        family.append(fam)
    return pd.DataFrame({"metabolite": names, "family": family, "text": texts})


def make_synthetic_cohort(n=N_SAMPLES, n_met=N_METABOLITES, seed=0,
                          n_informative=8, effect=0.55, family_signal=False):
    """A cohort with the shape of the real one and a planted signal.

    `n_informative` metabolites are shifted in cases by `effect` standard
    deviations, plus a mild age and smoking effect. Everything else is noise.

    `family_signal` decides *which* metabolites carry it, and so decides
    whether the embedding block can possibly help:

      False -- signal in metabolites chosen at random. Their descriptions have
               nothing in common, so the text view carries no information the
               abundances do not, and the ablation should show SEFA matching
               clinical + metabolites. This is the honest null.
      True  -- signal concentrated in one chemical family, whose members share
               vocabulary. The abundance-weighted embedding then points in a
               consistent direction for cases, which is the mechanism SEFA is
               built on. Use this to check the machinery responds when the
               assumption it rests on actually holds.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < CANCER_PREVALENCE).astype(int)

    # -- clinical block ----------------------------------------------------
    height = rng.normal(1.68, 0.09, n)
    weight = rng.normal(76, 15, n)
    clin = pd.DataFrame({
        "age": np.clip(rng.normal(62, 10, n) + 4.0 * y, 30, 90).round(1),
        "sex": rng.integers(0, 2, n),
        "race": (rng.random(n) < 0.90).astype(int),
        "height": height.round(2),
        "weight": weight.round(1),
        "bmi": (weight / height ** 2).round(1),
        "smoking_ever": (rng.random(n) < (0.54 + 0.39 * y)).astype(int),
        "smoking_former": 0, "smoking_current": 0,
        "pack_years": np.clip(rng.gamma(2, 12, n) + 14 * y, 0, None).round(1),
        "assay_batch": rng.integers(1, 5, n),
    })
    ever = clin["smoking_ever"] == 1
    current = ever & (rng.random(n) < 0.25)
    clin.loc[current, "smoking_current"] = 1
    clin.loc[ever & ~current, "smoking_former"] = 1
    clin.loc[~ever, "pack_years"] = 0.0

    # -- metabolite block: log-normal abundances, a few carrying signal ----
    mets = make_metabolite_texts(n_met, seed=seed)
    M = rng.lognormal(mean=0.0, sigma=0.6, size=(n, n_met))
    if family_signal:
        fam = mets["family"].iloc[rng.integers(0, mets["family"].nunique())]
        pool = np.flatnonzero((mets["family"] == fam).to_numpy())
        informative = rng.choice(pool, size=min(n_informative, len(pool)),
                                 replace=False)
    else:
        informative = rng.choice(n_met, size=n_informative, replace=False)
    for j in informative:
        M[y == 1, j] *= np.exp(effect * rng.normal(1.0, 0.15, (y == 1).sum()))
    X_met = pd.DataFrame(M.round(4), columns=mets["metabolite"])

    X = pd.concat([clin, X_met], axis=1)
    return X, pd.Series(y, name="cancer"), mets, sorted(informative.tolist())


# ===========================================================================
# 2.  TEXT -> EMBEDDINGS
# ===========================================================================
def embed_texts(texts, model=None, dim=EMB_DIM, seed=0, verbose=True):
    """Embed metabolite descriptions. Returns (matrix, backend_name).

    Tries a transformers checkpoint when one is named and the library is
    installed; otherwise falls back to TF-IDF + truncated SVD, which is
    deterministic and needs no download.
    """
    texts = list(texts)
    if model:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model)
            net = AutoModel.from_pretrained(model)
            net.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    batch = tok(texts[i:i + 16], padding=True, truncation=True,
                                max_length=256, return_tensors="pt")
                    hidden = net(**batch).last_hidden_state
                    # mean-pool over real tokens only; padding must not dilute
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    out.append(pooled.cpu().numpy())
            E = np.vstack(out)
            if verbose:
                print(f"  embeddings: {model} -> {E.shape}")
            return E, f"transformers:{model}"
        except ImportError:
            if verbose:
                print("  [warn] transformers/torch not installed; "
                      "falling back to TF-IDF + SVD", file=sys.stderr)
        except Exception as exc:                       # noqa: BLE001
            if verbose:
                print(f"  [warn] could not load {model!r} ({exc}); "
                      "falling back to TF-IDF + SVD", file=sys.stderr)

    tfidf = TfidfVectorizer(sublinear_tf=True, min_df=1,
                            ngram_range=(1, 2), stop_words="english")
    V = tfidf.fit_transform(texts)
    k = min(dim, V.shape[1] - 1, len(texts) - 1)
    E = TruncatedSVD(n_components=k, random_state=seed).fit_transform(V)
    if k < dim:                       # pad so the block width is stated exactly
        E = np.hstack([E, np.zeros((E.shape[0], dim - k))])
    if verbose:
        print(f"  embeddings: TF-IDF + SVD ({k} informative of {dim} dims) "
              f"-> {E.shape}")
    return E, "tfidf+svd"


# ===========================================================================
# 3.  SEFA FEATURE CONSTRUCTION
# ===========================================================================
def abundance_weighted_embedding(X_met: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Per-sample embedding: a convex combination of metabolite vectors.

    Weights are that sample's abundances, clipped at zero and normalised to
    sum to one. Convexity keeps every sample inside the convex hull of the
    metabolite vectors, so the block stays on the same scale regardless of a
    sample's total abundance -- a sample that is uniformly twice as
    concentrated maps to the same point, which is what makes this a
    composition rather than a magnitude.
    """
    W = np.clip(np.asarray(X_met, dtype=float), 0, None)
    total = W.sum(axis=1, keepdims=True)
    W = np.divide(W, total, out=np.full_like(W, 1 / W.shape[1]),
                  where=total > 0)
    return W @ E


@dataclass
class FeatureBlocks:
    clinical: list = field(default_factory=list)
    metabolite: list = field(default_factory=list)
    embedding: list = field(default_factory=list)

    @property
    def all(self):
        return self.clinical + self.metabolite + self.embedding


def build_features(X: pd.DataFrame, mets: pd.DataFrame, E: np.ndarray,
                   verbose=True):
    """Assemble [clinical | metabolites | abundance-weighted embedding]."""
    met_cols = list(mets["metabolite"])
    clin_cols = [c for c in X.columns if c not in met_cols]
    emb = abundance_weighted_embedding(X[met_cols].to_numpy(), E)
    emb_cols = [f"emb_{i}" for i in range(emb.shape[1])]
    full = pd.concat(
        [X[clin_cols].reset_index(drop=True),
         X[met_cols].reset_index(drop=True),
         pd.DataFrame(emb, columns=emb_cols)], axis=1)
    blocks = FeatureBlocks(clin_cols, met_cols, emb_cols)
    if verbose:
        print(f"  feature matrix: {full.shape[1]} columns "
              f"(clinical={len(clin_cols)}, metabolites={len(met_cols)}, "
              f"embedding={len(emb_cols)})")
    return full, blocks


# ===========================================================================
# 4.  PIPELINE
# ===========================================================================
def make_pipeline(max_features=MAX_FEATURES, C_select=0.1):
    """Scale -> L1 selection -> L2 logistic regression.

    Selection sits inside the pipeline so that, under cross-validation, it is
    refitted on each training fold. Selecting once on all the data and then
    cross-validating the classifier leaks the outcome into feature choice and
    inflates the estimate.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectFromModel(_l1_logistic(C_select, SEED_SELECT),
                                   max_features=max_features,
                                   threshold=-np.inf)),
        ("clf", LogisticRegression(solver="liblinear", max_iter=400,
                                   random_state=SEED_CLF)),
    ])


def evaluate(pipe, X_tr, y_tr, X_te, y_te, folds=5, label="", verbose=True):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED_CLF)
    scores = cross_validate(pipe, X_tr, y_tr, cv=cv,
                            scoring=["roc_auc", "average_precision", "accuracy"])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    res = dict(
        label=label,
        cv_auc=scores["test_roc_auc"].mean(), cv_auc_sd=scores["test_roc_auc"].std(),
        cv_ap=scores["test_average_precision"].mean(),
        cv_acc=scores["test_accuracy"].mean(),
        test_auc=roc_auc_score(y_te, proba),
        test_ap=average_precision_score(y_te, proba),
        test_acc=accuracy_score(y_te, pred),
        confusion=confusion_matrix(y_te, pred),
        pipeline=pipe,
    )
    if verbose:
        print(f"  {label:<28} CV AUC {res['cv_auc']:.3f} "
              f"± {res['cv_auc_sd']:.3f}   test AUC {res['test_auc']:.3f}   "
              f"test acc {res['test_acc']:.3f}")
    return res


def selected_features(pipe, columns):
    mask = pipe.named_steps["select"].get_support()
    return [c for c, keep in zip(columns, mask) if keep]


# ===========================================================================
# 5.  RUN
# ===========================================================================
def run(n=N_SAMPLES, n_met=N_METABOLITES, seed=0, model=None,
        max_features=MAX_FEATURES, folds=5, ablation=True,
        family_signal=False):
    print(__doc__.split("===============================================================================")[1].strip())
    print()
    print("1. synthetic cohort")
    X, y, mets, informative = make_synthetic_cohort(
        n, n_met, seed=seed, family_signal=family_signal)
    print(f"  {len(X)} samples, {int(y.sum())} cases / {int((1-y).sum())} controls")
    print(f"  planted signal in metabolite indices: {informative}")
    print(f"  signal placement: "
          f"{'one chemical family (embeddings can help)' if family_signal else 'random metabolites (embeddings should not help)'}")

    print("\n2. text -> embeddings")
    E, backend = embed_texts(mets["text"], model=model, seed=seed)

    print("\n3. feature construction")
    full, blocks = build_features(X, mets, E)

    X_tr, X_te, y_tr, y_te = train_test_split(
        full, y, test_size=TEST_FRACTION, stratify=y, random_state=SEED_CLF)
    print(f"  split: {len(X_tr)} train / {len(X_te)} test (stratified)")

    print(f"\n4. SEFA model ({folds}-fold CV on train, single held-out test)")
    pipe = make_pipeline(max_features)
    sefa = evaluate(pipe, X_tr[blocks.all], y_tr, X_te[blocks.all], y_te,
                    folds, "SEFA (all three blocks)")

    chosen = selected_features(sefa["pipeline"], blocks.all)
    kind = {c: ("clinical" if c in blocks.clinical else
                "metabolite" if c in blocks.metabolite else "embedding")
            for c in chosen}
    print(f"\n  {len(chosen)} features selected:")
    for k in ("clinical", "metabolite", "embedding"):
        got = [c for c in chosen if kind[c] == k]
        print(f"    {k:<12} {len(got):2d}  {', '.join(got[:6])}"
              f"{' ...' if len(got) > 6 else ''}")

    tn, fp, fn, tp = sefa["confusion"].ravel()
    print(f"\n  held-out confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(classification_report(y_te, sefa["pipeline"].predict(X_te[blocks.all]),
                                target_names=["control", "cancer"], digits=3))

    results = [sefa]
    if ablation:
        print("5. ablation — same pipeline, one block at a time")
        for name, cols in (("clinical only", blocks.clinical),
                           ("metabolites only", blocks.metabolite),
                           ("clinical + metabolites",
                            blocks.clinical + blocks.metabolite),
                           ("embedding only", blocks.embedding)):
            results.append(evaluate(make_pipeline(max_features),
                                    X_tr[cols], y_tr, X_te[cols], y_te,
                                    folds, name))
        print("\n  The comparison that matters is SEFA against "
              "'clinical + metabolites':\n  if the embedding block adds "
              "nothing, those two lines will agree.")

    print(f"\nembedding backend: {backend}")
    if backend == "tfidf+svd":
        print("NOTE: this is the bag-of-words fallback, not a language model. "
              "Pass --model to use the checkpoint from the study.")
    print("NOTE: synthetic data — these numbers are not the paper's results.")
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_SAMPLES,
                    help="synthetic cohort size")
    ap.add_argument("--metabolites", type=int, default=N_METABOLITES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None,
                    help="transformers checkpoint for the embeddings, e.g. a "
                         "MedBERT variant. Omitted -> TF-IDF + SVD fallback.")
    ap.add_argument("--max-features", type=int, default=MAX_FEATURES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--family-signal", action="store_true",
                    help="concentrate the planted signal in one chemical "
                         "family, the case in which the embedding block is "
                         "expected to add information")
    if argv is None and ("ipykernel" in sys.modules or "IPython" in sys.modules):
        argv = []
    args, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"  [note] ignoring: {unknown}", file=sys.stderr)

    run(n=args.n, n_met=args.metabolites, seed=args.seed, model=args.model,
        max_features=args.max_features, folds=args.folds,
        ablation=not args.no_ablation, family_signal=args.family_signal)
    return 0


if __name__ == "__main__":
    code = main()
    if "ipykernel" not in sys.modules:
        raise SystemExit(code)
