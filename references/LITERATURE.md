# Verified sources and method choices (2026-11-24)

## Primary data

- [Exgentic chat-only v2](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2), pinned `ccd4c607cb708b4bb9e043bdc63a9013df35a9bc`. Read the actual dataset card, Parquet schema, and upstream derivation script (saved here). Source of primary behavior sequences. Card says 10,056 sessions and 241,674 spans; locally recompute rather than copy these totals. No license field appears in this v2 card: do **not** assume the v1 CDLA license carries over; confirm terms before redistributing the corpus.
- [Exgentic full v2](https://huggingface.co/datasets/Exgentic/traces-v2), pinned `3968af0707dd39ba31f9ad7cdb2e8c12ccd692ce`. Actual compressed bytes are in manifest_full.json (478,998,275 bytes). Retains execution spans and task provenance. Used to recover `exgentic.session.task_id` for strict splits; raw files saved for feedback-oriented follow-up. Chat-only data removes simulator/judge chats, collapses some failed retries, and projects away original task provenance. Thus API error prevalence is selection-biased, not infrastructure reliability.
- [AgentRx](https://huggingface.co/datasets/microsoft/AgentRx) and [implementation](https://github.com/microsoft/AgentRx): failed trajectories with failure/root-cause labels; useful external diagnostic validation, unsuitable as the primary binary outcome comparison. The web dataset card was readable, direct raw README request returned 401 (saved HTTP outcome, not an empty claimed download). [Paper](https://arxiv.org/abs/2602.02475). No paid judge pipeline is run.

## Failure analysis

[Cemri et al., Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/html/2503.13657v3), arXiv v3, 2025; [code](https://github.com/multi-agent-systems-failure-taxonomy/MAST). Read abstract, dataset and taxonomy sections. MAST derives 14 failure types in three groups from expert annotation, then scales annotation using an LLM judge. We borrow its emphasis on repetition and termination as case-analysis hypotheses; we do not equate deterministic tool categories with semantic root-cause labels. Our corpus is mainly agent-under-test calls, not a replication of MAST's multi-agent causal diagnosis.

## Early detection

[Sergio Talavera, Early Failure Detection in Web Navigation Agents via Closed Sequential Pattern Mining](https://scholarworks.sjsu.edu/etd_theses/5803/), **MS thesis, Spring 2026**, San José State University, DOI 10.31979/etd.mha6-7b5u. Verified institutional record and abstract. It describes prefix symbolization and BIDE+ pattern matching; motivates fixed-K interpretable baselines and cross-domain checks here. Full thesis PDF and implementation were not audited; we do not claim a faithful reproduction or compare its reported scores to ours.

## Sequence mining

- [Pei et al., PrefixSpan, ICDE 2001](https://scholars.duke.edu/publication/1530847); expanded [TKDE 2004](https://ieeexplore.ieee.org/document/1339268/), DOI 10.1109/TKDE.2004.77. Prefix projection grows frequent subsequences. We implement the singleton-itemset case, maximum length 3, unlimited gaps, trajectory-level support. It is checked against brute-force enumeration on small sequences.
- [SPMF PrefixSpan implementation documentation](https://www.philippe-fournier-viger.com/spmf/PrefixSpan.php): consulted formal support definition and length bounds.
- [SPMF BIDE+ documentation](https://www.philippe-fournier-viger.com/spmf/BIDEPlus.php): verified a maintained Java implementation and its closedness definition; original BIDE is Wang & Han, ICDE 2004. We **do not run BIDE+**. Exact support-set deduplication within our length-bounded candidate family reduces redundant patterns, but is not global closed sequential mining.
- N-grams impose adjacency, whereas PrefixSpan allows gaps. Comparing both is a targeted representation test, not an algorithm sweep. Multiplicity is corrected by Benjamini–Hochberg across both discovery families; held-out p values are separate exploratory evidence because repeated runs of the same task violate independent-row assumptions.

## Process mining scope

[Process Mining Manifesto, IEEE Task Force (2011)](https://www.tf-pm.org/resources/manifesto): event-log perspective motivates mapping cases to task executions and activities to deterministic events. This phase computes directly-follows transition matrices (pooled event weighting); it does not claim Petri-net discovery, conformance checking, causal workflow reconstruction, or a full process-mining benchmark.

## Identifier provenance audit

The downloaded public Exgentic source snapshot is in `exgentic-main/`. See `docs/output-format.md` and `src/exgentic/core/types/session.py`: session hashes include agent/model, so session IDs cannot group equivalent tasks. Full OTel exporter `src/exgentic/observers/handlers/otel.py` sets `exgentic.session.task_id`. Source was retrieved as a main-branch archive for schema interpretation, not used as an execution dependency; data are pinned independently. Session hash / prompt hash grouping was considered and rejected before evaluation. Original task ID + benchmark is the final grouping key.
