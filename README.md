# SEFA — Semantic Embedding Feature Augmentation

Reference implementation of the SEFA method from SEFA: Semantic Embedding-Based Feature Augmentation of Biomedical
Language-Model Embeddings Improves Interpretable Metabolomic Prediction of
Lung Cancer
Biomedicines, 2026).

SEFA augments a targeted plasma metabolomics panel with language-model
embeddings of metabolite text descriptions. Each metabolite's description is
embedded, and a per-sample vector is formed as a convex combination of those
embeddings weighted by that sample's measured abundances. Clinical variables,
measured metabolites and the embedding block are concatenated, and an
L1-penalised logistic regression selects a compact signature.

```
[ clinical | measured metabolites | abundance-weighted embedding ]
[    11    |         149          |             768             ]  = 928
```

## Run it

```bash
pip install -r requirements.txt
python sefa.py
```

No arguments needed. The script generates a synthetic cohort, embeds synthetic
metabolite descriptions, builds the feature matrix, fits the pipeline with
five-fold cross-validation, evaluates on a held-out split, and prints a block
ablation.

```bash
python sefa.py --model <medbert-checkpoint>   # embed with transformers
python sefa.py --family-signal                # signal in one chemical family
python sefa.py --seed 7 --n 400               # smaller, different draw
python sefa.py --help
```

## The data here is synthetic

This repository contains **no participant data**. `make_synthetic_cohort()`
draws from distributions chosen to match the study's *shape* — sample size,
class balance, feature counts, and a planted signal — so that the pipeline can
be read and executed. **The numbers it prints are properties of the simulation
and are not the results reported in the manuscript.** See Data availability
below for the real data.

## Embeddings from text

`embed_texts()` has two backends:

| Backend | When | Note |
|---|---|---|
| transformers | `--model <checkpoint>` given and torch installed | Mean-pools the last hidden state over non-padding tokens. This is what the study used. |
| TF-IDF + truncated SVD | otherwise | Deterministic, no download. A bag-of-words projection, **not** a language model — do not report results from it as SEFA. |

Which backend ran is printed and returned, so the two cannot be confused.

## A structural property of the construction

The abundance-weighted embedding is a linear map of the metabolite block:
without row normalisation it is exactly `X_met @ E`. Regressing each embedding
dimension on the metabolite columns gives R² ≈ 0.995–1.000. A *linear*
classifier given both blocks therefore cannot extract information from the
embedding that it could not already reach through the metabolites; only the
row normalisation, a compositional transform, contributes anything new.

The built-in ablation exposes this: SEFA typically comes out level with
`clinical + metabolites`, including when the planted signal is concentrated in
a single chemical family. This is expected behaviour of the construction, not
a defect in the simulation. It is documented here so that anyone evaluating the
method can see it, and because it bears on how the embedding block should be
motivated — for example by transfer to metabolites absent from the assay,
structured regularisation over correlated features, or the semantic
neighbourhoods used for pathway interpretation, rather than by added
discrimination at a fixed feature budget.

## Reproducibility

Random seeds are fixed (`0` for feature selection, `42` for the classifier and
the split), so repeated runs at the same `--seed` are identical. Feature
selection sits inside the pipeline, so under cross-validation it is refitted on
each training fold rather than chosen once on all the data.

## Data availability

Participant-level metabolomic and clinical data are not publicly available
because they contain potentially identifying health information. De-identified
data are available from \<CUSTODIAN\> on reasonable request, subject to a data
use agreement and \<ETHICS APPROVAL NUMBER\>.

## Citation

> \<AUTHORS\>. \<TITLE\>. \<JOURNAL\>. 2026. doi:\<ARTICLE DOI\>

## License

MIT — see [LICENSE](LICENSE).
