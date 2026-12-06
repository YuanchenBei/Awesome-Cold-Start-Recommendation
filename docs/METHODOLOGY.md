# Selection, taxonomy, and counting rules

This catalog snapshot was prepared on December 6, 2026. It combines the existing repository with primary-source screening of 2025–2026 research. It is a curated reading resource, not a systematic-review claim of exhaustive coverage or an independent replication of every experiment.

## Scope

Include research on new users, new items, new domains or services, limited-history adaptation, and the evaluation of these settings. The personalization extension includes eliciting preferences, adapting language models or reward models from a few user examples, and transferring user profiles or memory. Related generative tokenization and user-simulation papers are retained as methodological context and explicitly labeled.

Do not equate long-tail performance with strict cold start. Likewise, “cold-start SFT” used to initialize reinforcement learning is not evidence of a user/item cold-start task. Generic model training, server startup, agent safety warm-up, and sparse-data work without a demonstrated connection to recommendation or user personalization are excluded from the update.

“Direct” indicates that the paper explicitly studies a cold-start or sparse-user setting. It does not certify its claims or imply a common protocol. Inspect the original evaluation before comparing performance. “Related context” is deliberately excluded from the direct-research subtotal. Older records retained from the repository are labeled “historical” when their detailed relevance was not re-audited in this update.

## Sources and publication status

Titles, identities, abstracts and methods were checked against arXiv records, publisher-deposited Crossref metadata, official proceedings, author papers, or author institutional pages. The earlier manuscript bibliography and literature tables were used as leads, not as independent publication evidence. Each newly curated record stores a concise classification rationale and its source URLs in `data/papers.json`.

The displayed statuses are:

- **Published:** supported by publisher metadata, official proceedings, or an institutional publication record. A conference companion, demo, industry track, or workshop is identified where known.
- **Accepted, author-reported:** explicitly stated in the author's arXiv metadata or final-paper materials, without independent proceedings confirmation. This includes non-archival workshops, which remain labeled as such.
- **arXiv preprint:** no verified acceptance is asserted. Submission to a conference alone does not establish acceptance.

A publisher access block is not interpreted as a broken paper or evidence of acceptance. One unresolved author-supplied DOI is omitted from the displayed links and recorded in the review notes. Publication information may change after this snapshot.

## Identity and years

A work has one registry entry, even when it has a preprint and a proceedings version. Identical arXiv IDs, verified DOIs, normalized full titles and manually inspected near-matches are reconciled. Different papers sharing an acronym are not merged: for example, the two DisCo works study different problems.

The year is the cited published version's bibliographic year when verified. For journals, this may be the issue/version year rather than the first online date. Otherwise, an explicit accepted conference year is used, or the first preprint year if the publication year is unknown. First preprint dates are retained when available; revising an arXiv file does not create a new work or independently change its year.

Within each year, precisely dated cited versions are listed newest first. Entries known only to year follow dated entries, with their first preprint date used as a secondary order when available. A missing month/day is not invented. The totals therefore must not be interpreted as counts of first-ever public releases in each year.

## Taxonomy

The four manuscript knowledge scopes remain: Content Features, Graph Relations, Domain Information, and World Knowledge from LLMs. The revised leaves include Generative Completion and Uncertainty; Reasoning and Post-training; Semantic Identifiers and Generative Recommendation; and Agentic Recommendation and User Simulation.

Each work receives one primary leaf according to its main source of cold-start information and method. Its rationale describes hybrid mechanisms. The semantic-ID leaf includes explicitly labeled related generative architectures, as it does in the survey's discussion; semantic tokens or a Transformer do not by themselves establish the use of LLM world knowledge. Non-LLM diffusion, multimodal quantization, and graph distillation are classified by their actual mechanisms.

Broader Personalization and Evaluation and Resources are browsing extensions, not new knowledge scopes in the manuscript. Agent simulation fidelity is distinguished from recommendation accuracy, and evaluation resources are distinguished from models.

## Counts and the manuscript

The manuscript's fixed study statistics are **342 studies through August 31, 2026**, comprising **182 through 2024, 78 in 2025, and 82 in January–August 2026**. Those figures remain unchanged.

This repository extends the time window to December 6, 2026 and broadens the reading scope. Its registry is not a one-to-one reconstruction of the manuscript's 342-study corpus. In particular, the earlier local literature tables did not supply a complete, independently verifiable 342-entry inventory. Meeting or exceeding the manuscript's annual totals does not establish that all of those exact studies are present.

The year view and category view are generated from the same registry, listing every work exactly once per view. Reading a work in both views never increases the unique count. Surveys and external toolbox links are not added to the research-work total.

## Maintaining the catalog

Edit `data/papers.json` and, if necessary, `data/taxonomy.json`. Preserve the stable record IDs. Add the paper's source link, publication evidence, primary category, relevance label, and a short explanation of its task and mechanism. Then run:

```sh
python3 scripts/render_catalog.py
python3 scripts/validate_catalog.py
```

`README.md` and `LOCAL_PREVIEW.html` are generated views. `data/summary.json` is generated by validation. Local previews, review reports, discovery caches, and preparation scripts are excluded from version control.
