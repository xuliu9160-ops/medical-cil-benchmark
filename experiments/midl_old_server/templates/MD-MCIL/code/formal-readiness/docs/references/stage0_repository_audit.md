# Stage 0A — Repository audit

Date: 2026-08-18
Revised: 2026-08-18 (Stage 0B) — clarified MedCoSS architecture provenance:
removed the "canonical plain ViT-B" and "`update_module` = architecture boundary"
over-statements, and added the RE-MCIL Core Architecture Decision.
Scope: repository bootstrap, reference provenance, and MedCoSS source mapping.
No models, losses, datasets, trainers, or continual-learning methods were implemented.

## 1. Cloned repositories (pinned)

| repo | category | default branch | commit (40-char) | commit date | license | copy policy |
| ---- | -------- | -------------- | ---------------- | ----------- | ------- | ----------- |
| MedCoSS | official_author_repo | main | `4ddc58f58eae0e6abf3aedfe355cd669d0187631` | 2024-10-20 | custom non-commercial BSD-style | semantic_reference_only |
| LearningWithoutForgetting | official_author_repo | release | `795176d49017663ae76455e6536b4c2b7caf35fe` | 2020-03-28 | non-standard BSD (advertising clause) | unknown_pending_review |
| MAS-Memory-Aware-Synapses | official_author_repo | master | `c3e6a855cdde588fb74aeb876f84340eb6090ad5` | 2018-10-08 | **NONE** | semantic_reference_only |
| agem (A-GEM) | official_author_repo | main | `45421499483b28935491251e9e821c55e8b3c089` | 2019-02-28 | MIT | copy_allowed_after_license_review |
| mammoth | official_framework | master | `e75a491c69fd729edeb01431afb753d9157d9a81` | 2026-05-20 | MIT (+ CC BY-NC 4.0 gem_license) | copy_allowed_after_license_review |
| avalanche | third_party_crosscheck | master | `eb075be393e1f458b2c352514ff6c17b5a2c0f4e` | 2025-03-11 | MIT | copy_allowed_after_license_review |

Notable:
- **A-GEM is archived** (`archived: true` via GitHub API).
- **MAS has no LICENSE file** -> `semantic_reference_only`.
- **MedCoSS** uses a custom non-commercial license (not a standard SPDX).
- **LwF** default branch is `release` (not `master`/`main`).

## 2. EWC provenance note

EWC has **no author repository that qualifies as an official "standard supervised
classification" implementation**. Avalanche and Mammoth both ship EWC as
third-party / framework reimplementations and are recorded as
`third_party_crosscheck` / `official_framework` respectively — **not** "official
EWC implementation".

## 3. MedCoSS source mapping

Paper: *Continual Self-supervised Learning: Towards Universal Multi-modal Medical
Data Representation Learning* (CVPR 2024, arXiv:2311.17597).

The pretraining model is `Unified_Model` in `model/Unimodel.py`. The shared
encoder / tokenizer topology is established by the object construction itself:
`self.fused_encoder = Encoder()`, `self.token_embed`, and `self.video_embed` are
created in `Unified_Model.__init__` (`model/Unimodel.py:140-142`) and are the same
objects invoked in `forward` for every input dimension.

The list `update_module = ["fused_encoder", "token_embed", "cls_token",
"video_embed"]` in `main_pretrain_medcoss.py:180` is only a **training / update
policy** — which modules participate in the current weight-loading / optimization
run. It is **not** a formal definition of an architecture boundary and must not be
read as one. The shared-encoder evidence comes from object construction,
`self.fused_encoder`, the 2D/3D tokenization path, and the fact that `forward`
routes every input dimension through the same encoder object (see Q5).

### Q1 — Where are the per-dimension / per-modality tokenizers defined?

`model/Base_module.py`:
- 1D / text: `TokenBaseEmbedding` (`nn.Embedding`, vocab 49411, dim 768) — `Base_module.py:363-453`.
- 2D image: `VideoBaseEmbedding.embeddings = nn.Conv2d(3, 768, k=16, s=16)` — `Base_module.py:520`.
- 3D image: `VideoBaseEmbedding.embeddings_3D = nn.Conv3d(1, 768, k=16, s=16)` — `Base_module.py:521`.

Dispatch in `Unified_Model._tokenize` — `model/Unimodel.py:203-210`:
`'2D image'|'3D image' -> video_embed`, `'text' -> token_embed`.

Note: the class is named `VideoBaseEmbedding` but handles 2D/3D **image** patch
embedding; there is no separate video modality in MedCoSS. The paper's "BPE
tokenizer for text" maps to the `nn.Embedding` token embedding (actual BPE
subword encoding is a preprocessing step, not in the model).

### Q2 — Where is the shared transformer / ViT encoder defined?

- `Encoder` (12 × `TransformerEncoderLayer`) — `model/Unimodel.py:41-70`.
- `TransformerEncoderLayer` (self-attn + FFN) — `model/Base_module.py:121-320`.
- Instantiated as `self.fused_encoder = Encoder()` — `model/Unimodel.py:140`.

### Q3 — Where is the ViT backbone configured?

`model/Unimodel.py:44-61` (Encoder): 12 layers, `d_model=768`, `nhead=12`,
`dim_feedforward=3072`, `activation=gelu`, `layer_scale=True`,
`ls_init_values=1e-3`, `batch_first=True`, `norm_first=True`.

MedCoSS's shared encoder has a **ViT-Base-sized configuration**: 12 transformer
layers, hidden dimension 768, and 12 attention heads. However, the repository
implements its own Transformer / Uni-Perceiver-derived encoder stack, including
implementation-specific details such as its custom `TransformerEncoderLayer`
(`model/Base_module.py:121-320`). Therefore this audit does **not** claim that the
MedCoSS `fused_encoder` is implementation-identical to a canonical plain ViT-B/16.

`Unified_Model.__init__` (`model/Unimodel.py:136`) defaults `patch_size=16`,
`embed_dim=768`, `decoder_embed_dim=512`, `decoder_depth=8`, `decoder_num_heads=16`.
The MIM decoder blocks use `timm.models.vision_transformer.Block`
(`model/Unimodel.py:6, 162-164`). The encoder itself uses the project's own
`TransformerEncoderLayer`, not timm.

### Q4 — Where is the downstream classifier?

The **pretraining** `Unified_Model` (`model/Unimodel.py`) has **no** classification
head — it only returns MIM/MLM losses and features. Downstream heads live in
per-task **bundled copies** of the model under `Downstream/*/model/Unimodel.py`:
- 1D text cls (PudMed20k): `nn.Linear(embed_dim, num_classes)` — `Downstream/Dim_1/PudMed20k/model/Unimodel.py:130`.
- 2D cls (Chest_XR / NCT_CRC_HE): `self.head = nn.Linear(768, num_classes)` — `Downstream/Dim_2/Chest_XR/model/Unimodel.py:134`, `Downstream/Dim_2/NCT_CRC_HE/model/Unimodel.py:152`.
- 3D cls (RICORD): `nn.Linear(768, num_classes)` — `Downstream/Dim_3/RICORD/model/Unimodel.py:146`.
- Segmentation heads (e.g. 3D `UnetOutBlock`): `Downstream/Dim_3/VSseg/model/Unimodel.py:234`.

Paper Appendix A.1 describes these as per-task MLP heads (1- or 2-layer) appended
to the frozen encoder.

### Q5 — Can source confirm that different inputs share the same encoder?

**Yes.** `Unified_Model.__init__` creates a single `self.fused_encoder = Encoder()`
(`model/Unimodel.py:140`), and `forward` routes **both** the image branch
(`model/Unimodel.py:340`, `self.fused_encoder(x, None)`) and the text branch
(`model/Unimodel.py:362`, `self.fused_encoder(data["data"], mask_attention)`)
through it. Confirmed from source, not from README.

### Q6 — Which continual-SSL components are NOT part of the RE-MCIL public model?

The following are MedCoSS-specific continual self-supervised learning machinery,
distinct from the shared encoder/tokenizer core:
- **Rehearsal buffer + k-means sampling** — `main_buffer_kmean.py`.
- **Feature distillation** (frozen teacher + MSE) — `engine_pretrain_er.py`,
  `Teacher_Unified_Model` in `model/Unimodel_Teacher.py`.
- **Intra-modal mixup (IMM)** — implemented in the ER training engine.
- **MIM/MLM pretext heads** (masked-image decoder, MLM head) — `model/Unimodel.py`
  (`forward_decoder`, `MLMHead`) — pretext-task-specific, dropped on transfer.
- The **sequential multi-stage pre-training** orchestration itself
  (`main_pretrain_medcoss.py`).

RE-MCIL's public model borrows MedCoSS's **dimension-specific tokenization +
shared-encoder topology**. Its exact architecture (plain ViT-B-style encoder, two
tokenizers, one cumulative head) is a RE-MCIL benchmark decision — see the
subsections below. The rehearsal/distillation/mixup/pretext components above are
out of scope for the public core.

### Tokenizer — MedCoSS mechanism vs RE-MCIL adaptation

MedCoSS source:
- the 2D embedding path uses `nn.Conv2d` (`model/Base_module.py:520`);
- the 3D embedding path uses `nn.Conv3d` (`model/Base_module.py:521`);
- both live inside MedCoSS's own `VideoBaseEmbedding` tokenization architecture.

RE-MCIL requirement (benchmark protocol):

```
2D tokenizer ─┐
              ├── one shared encoder
3D tokenizer ─┘
```

- the 2D tokenizer and the 3D tokenizer are both instantiated **before T0 begins**;
- both count toward the model parameter count;
- the input tensor dimensionality selects which tokenizer is used;
- the tokenizer choice does **not** select the classifier;
- `forward` does not receive `task_id` / `stage_id` / `dataset_name`.

RE-MCIL therefore borrows the **topology** (dimension-specific tokenization +
shared encoder), not a line-by-line copy of MedCoSS's tokenizer implementation.

### RE-MCIL Core Architecture Decision

The RE-MCIL public backbone is defined **by the benchmark protocol**, not as a
claim of exact MedCoSS reproduction:

- plain ViT-B-style encoder;
- 12 transformer blocks;
- embedding dimension = 768;
- 12 attention heads;
- **one** encoder object;
- both the 2D and 3D tokenizers call this one encoder.

This is a **RE-MCIL benchmark design decision**. It is **not** a statement that
MedCoSS's `fused_encoder` is a canonical plain ViT-B. Stage 1 must not copy
MedCoSS's `fused_encoder` and then label it "plain ViT-B" merely because it is
L12 / H768 / 12 heads.

### Downstream head adaptation

MedCoSS's downstream repository gives each task its own classifier / segmentation
head (per-task `Unified_Model` copies under `Downstream/*/model/Unimodel.py`).

RE-MCIL instead adopts **one cumulative multi-label sigmoid head**. This is a
benchmark adaptation. It must not be written as "MedCoSS itself uses a single
cumulative classifier" — that is not true of the MedCoSS source.

### Initialization / pretraining strategy (undecided)

Stage 0 audits architecture only. It does **not** choose the RE-MCIL
initialization / pretraining strategy. No decision has been made among:

- MedCoSS pretrained checkpoints;
- ImageNet-pretrained ViT weights;
- random initialization;
- other foundation-model weights.

The future public core must make initialization a single, configurable setting so
that all baselines use the **exact same** initialization. No pretrained weights are
downloaded in stage 0.

## 4. Paper / source discrepancies (observed)

1. **Duplicate model copies**: MedCoSS bundles a separate `model/Unimodel.py`
   (and `Base_module.py`) per downstream task, plus the top-level pretraining
   `Unified_Model`. The shared encoder is duplicated across all of them, not
   factored into a single import.
2. **Downstream head location**: the paper's Appendix A.1 MLP heads are not in
   the pretraining `Unified_Model`; they exist only in the per-task copies.
3. **"BPE tokenizer" vs source**: the paper says a BPE tokenizer is used for text,
   but the model only contains an `nn.Embedding` (BPE encoding is done in data
   preprocessing / dataloader).
4. **Classifier depth**: paper Appendix A.1 says PudMed20k/RICORD use a 2-layer
   MLP, but the source uses a single `nn.Linear(embed_dim, num_classes)`.

These are evidence-based observations; none block stage 0A (mapping only).

## 5. Risks / TODO

- MedCoSS license is non-commercial and custom; RE-MCIL will semantic-reimplement
  the shared-topology idea rather than copy MedCoSS source (copy_policy =
  `semantic_reference_only`).
- MAS has no license; semantic reference only.
- LwF license has an advertising clause; review before reuse.
- A-GEM is archived; pin is stable but upstream is frozen.
- The 6 advanced medical methods (RCLP, CRCL, CCSI, DynaMMo, ACL, GC2) are
  registered but not yet cloned; their paper titles / categories / licenses are
  `null` and must be filled at clone time.
- PDF text was extracted with PyPDF2 (poppler/pdftotext not installed); figures
  were not rendered, only text was read.
- MedCoSS downstream code is heterogeneous (partially stale APIs); treat the
  top-level `model/Unimodel.py` as the authoritative pretraining model.
