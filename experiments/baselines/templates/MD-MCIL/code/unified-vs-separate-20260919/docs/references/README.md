# Reference sources

This directory tracks the **provenance** of every external repository that RE-MCIL
references, clones, or cross-checks.

## Files

- [`reference_sources.yaml`](reference_sources.yaml) — the machine-readable registry.
  One entry per repository, with the fields described below.
- [`stage0_repository_audit.md`](stage0_repository_audit.md) — stage 0A audit,
  including license analysis, repository pins, and the MedCoSS source mapping.

## Registry schema

Each entry records at least:

| field                | meaning                                                             |
| -------------------- | ------------------------------------------------------------------- |
| `name`               | repository short name                                               |
| `category`           | `official_author_repo` \| `official_framework` \| `third_party_crosscheck` |
| `paper_title`        | associated paper title                                              |
| `paper_url`          | canonical paper URL (arXiv/venue)                                   |
| `remote_url`         | git remote                                                          |
| `local_path`         | clone destination under `third_party/reference_repos/`              |
| `status`             | `cloned_and_pinned` \| `planned_not_cloned`                         |
| `resolved_commit`    | full 40-char commit SHA (when cloned)                               |
| `default_branch`     | upstream default branch                                             |
| `access_date`        | date the repository was accessed / pinned                           |
| `license_file`       | path to license file (or `null` if none)                            |
| `license_spdx_or_text` | SPDX identifier or description of the license                    |
| `copy_policy`        | see below                                                           |
| `notes`              | free-form provenance / caveats                                      |

## copy_policy

- `copy_allowed_after_license_review` — permissive license (MIT/BSD/Apache); code
  may be copied **only after** an explicit license review.
- `semantic_reference_only` — no usable/clear license; reference for ideas and
  architecture only, **no** code copying.
- `unknown_pending_review` — custom / unclear license; reuse decision deferred.

## Policy

A **public GitHub repository does not automatically grant the right to copy code**.
If a repository has no `LICENSE` file, or its license cannot be clearly determined,
its `copy_policy` is set to `semantic_reference_only`.

Cloned repositories live under `third_party/reference_repos/` and are **ignored by
git** (see the top-level `.gitignore`). They are never modified, never committed,
and no project branch is created inside them.

## Implementation provenance policy

The public core defaults to **semantic reimplementation** rather than copying
third-party source code. In particular, for **MedCoSS**, **MAS**, and **LwF**,
source files must **not** be copied into `src/remcil/` until a file-level
license / provenance review has been completed again for the specific files.

Permitted actions without that review:

- reading the reference source;
- comparing it against the paper formulas;
- comparing class / function structure;
- independently reimplementing the algorithm semantics.

Every future method audit must record:

```
paper mechanism
reference source
RE-MCIL implementation
adaptation
known deviation
```
