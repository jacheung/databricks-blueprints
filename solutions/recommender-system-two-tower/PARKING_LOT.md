# Parking Lot

Items deferred for future work. Reference these before starting new sessions on this project.

---

## 1 — Tower Architecture Progression: Simple → Complex

**What:** Expand the two-tower model section into an explicit instructional arc that walks users from the minimal
architecture to a production-grade design, paired with a large dataset and multi-GPU training.

**Progression to document:**

| Stage | Architecture | When to use |
|---|---|---|
| **1 — Baseline** | `[ID emb ‖ features] → 2-layer MLP → L2-norm` | Small dataset (<100K users), few features, fast iteration |
| **2 — Separate branches** | ID emb and feature vector processed by separate sub-MLPs before merge | Feature set is heterogeneous; don't want dense feature gradients drowning embedding signal |
| **3 — Deeper + residual** | 3-4 layer MLP with residual connections, BatchNorm | Larger dataset; training instability or underfitting observed |
| **4 — Gating** | Learned sigmoid gate over feature vector before concat | Many features of uneven quality; let model suppress noise |
| **5 — Asymmetric + dropout** | Deeper user tower than item tower, dropout on both | Millions of users; ID embedding starts memorising without regularisation |

**Why deferred:** The deeper architectures only make sense once the dataset is large enough to need the capacity.
On small data a 4-layer tower with gating just overfits.

**Entry point:** `03_train_towers` model definition: add configurable `tower_depth` and `use_gating` parameters, and
a markdown cell before the model definition that narrates the progression.

---

## 2 — Ranker over the top 200

**What:** A GBDT or DCN ranker on its own endpoint, scoring the two-tower top 200 with fresh item features and
user × candidate crosses, trained on logged impressions (click < cart < purchase). Diagrams already exist:
`docs/make_*.py --with-ranker` writes `docs/with_ranker/`.

**Why deferred:** Retrieval first; the ranker needs serving logs from a running retrieval endpoint.

---

## 3 — Image embeddings for the item tower

**What:** An image embedding per product as an item feature.

**Why deferred:** ESCI has no product images.
