# Phase 1 analysis protocol

## Data, outcome, unit

Data revisions and file hashes are fixed in manifests. One row is an agent session, but **the independent grouping unit is original benchmark task** (`benchmark:exgentic.session.task_id`). Session hash is configuration-dependent, not a task identifier. 18 chat-only sessions lack original task provenance in the full corpus and are excluded from inference, while retained in raw and processed data. Repeated model/harness runs of one task stay in the same partition.

Primary success is **full benchmark score == 1**; failure includes partial AppWorld completion. Original `success` remains in `raw_success`. SWE-bench code `_apply_harness_data` defines success using `hd.error is None`; `_build_summary` defines score using resolved status. There are real discrepancies, not missing-label imputation. Tau retail has additional discrepancies; use score consistently, and treat label semantics across benchmarks as a limitation. No status string is used as an input feature.

## Behavior abstraction

The adapter only inspects original structured fields, never outcome labels. Successful chat outputs yield one event per tool call in recorded output order; an API-error span yields `api_error`; no-tool outputs yield `code_text` when deterministic code markers appear, otherwise `text`; absent output on a non-error span yields `missing_output` (observability gap, not inactivity). Code-text means code-like output, **not verified execution**. Tool-name prefixes are normalized for matching, while original names are retained. Rules are ordered and documented directly in `src/prepare.py`: finish, communication, authentication, search, read/query, modification, code (test/edit/inspect/other), planning, other-tool. Shell intent is a heuristic based on arguments and can misclassify mixed commands; `other_tool` remains observable.

Coarse mapping combines search/read into retrieve, code categories into code, authentication into access; other categories remain separate. Thus representation is intentionally dependent on observability in each harness. Model-generated reasoning is not relabeled as verified strategy switching. We record adjacent exact name+argument repeats separately. Tool responses are deduplicated by response ID **within each session** and counted when first present in an input; they are not semantic tool-error annotations. `api_error` means LLM/API span failure, not environment tool failure. Detailed tool error parsing is deferred rather than inferred from arbitrary occurrences of “error” in text.

Events store file, row group, row index, span index (step), span ID, output message and part. Several calls in one LLM response share the same step; serialized order is the logged order, not proven environmental execution order. Prefix K always means **K observed LLM calls**, not K tool events. Historical input messages are not recounted as fresh actions.

## Discovery and statistics

75/25 GroupShuffleSplit on original task, seed 2026. Mine only training sessions: contiguous 1–3-grams and singleton-itemset PrefixSpan subsequences (unlimited gaps, length ≤3, support ≥5%, minimum 10 sessions). Support is per trajectory, not raw occurrence count. Collapse candidates with identical training support sets within each family, keeping the longest then lexical order. This is bounded redundancy reduction, not BIDE+ or global closedness.

Fisher exact two-sided p values; odds ratios use 0.5 correction; Benjamini–Hochberg over both discovery families together. Validate the same fixed patterns on held-out tasks, without re-ranking by test outcomes. Fisher p values are **row-level exploratory evidence**, as sessions sharing tasks are dependent. Task-cluster bootstrap gives 95% percentile intervals (400 resamples) for selected held-out odds ratios. Discovery FDR is also approximate under task dependence; bootstrap validation is the stronger evidence.

CMH descriptive controls for top 30 discovery patterns: (1) original task; (2) original task × model × floor(log2(observed full length)). Informative strata counts are explicit; these controls use the full cohort and are not independent confirmation. Length is valid for retrospective association, never an early-prediction feature. These sparse controls do not simultaneously isolate harness, model, task and length; residual confounding remains. We do not present nominal CMH p values as multiplicity-corrected discoveries or causal proof. Post-outcome length control can itself introduce bias.

## Early prediction and generalization

Landmarks K=3/5/10/20 calls; evaluate only runs with at least K observed calls. Include all events generated through call K. Different K values therefore describe **different survivor cohorts**; coverage and failure prevalence are essential. A completed run at exactly K can be included: this is a landmark baseline, not a guaranteed pre-termination alarm or measured resource-saving policy.

Features: statistics (observed event count, unique actions, exact repeats, adjacent action-category switches); action counts; binary observed n-grams plus action counts; 50 training-ranked PrefixSpan pattern indicators; fusion. Logistic regression C=1, liblinear, max_iter=1000; no hyperparameter search. A training-class-prior baseline is included. Metadata-only (benchmark/model/harness known before execution) and metadata+grams assess identity confounding. Pattern mining and label-based ranking repeat separately inside each training split and K prefix; vectorizer fits only training data. No final length/status/score/token totals are model inputs. F1 uses fixed threshold 0.5.

Seeds 2026/2027/2028 are all retained; min/max shading is variation across splits, **not** a confidence interval. Fine/coarse and shuffled-order comparisons use seed 2026; within-prefix action shuffling preserves action counts, with the same shuffle procedure applied independently per run to train and test. It is one random shuffle realization, not a permutation significance test. Paired AUROC differences receive task-cluster bootstrap intervals.

Cold transfer at K=5: use the seed-2026 task split, remove a model/domain entirely from training, evaluate that model/domain only on held-out tasks. Thus no overlapping tasks or held-out axis value appear in training. This is a challenging cold-task plus cold-identity test, not the easier same-task model transfer setting. Labels from the test partition never select model/features/pattern thresholds.

## Boundaries

No LLM judge, paid API, GPU, synthetic trajectory generation, or benchmark agent rerun. No full BIDE+ reproduction, clustering claim, semantic root-cause taxonomy, causal intervention, or compute-savings claim. Negative results and the superseded raw-success diagnostic are retained. The data card has no explicit v2 license metadata; verify terms before public corpus redistribution.
