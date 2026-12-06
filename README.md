# Awesome Cold-Start Recommendation and Personalization

<div align="center">
<img src="figs/KnowledgeScope_CSR.png" alt="Knowledge scopes for cold-start recommendation" width="650"/>
</div>

<div align="center">
  <a href="https://awesome.re"><img src="https://awesome.re/badge.svg" alt="Awesome"/></a>
  <a href="https://github.com/YuanchenBei/Awesome-Cold-Start-Recommendation/pulls"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"/></a>
  <a href="https://github.com/YuanchenBei/Awesome-Cold-Start-Recommendation/stargazers"><img src="https://img.shields.io/github/stars/YuanchenBei/Awesome-Cold-Start-Recommendation?style=social" alt="GitHub stars"/></a>
</div>

📚 A curated collection of research on **cold-start recommendation** and **cold or sparse-user personalization**. The core taxonomy follows our survey's four knowledge sources: content features, graph relations, domain information, and world knowledge from LLMs.

**Survey:** [arXiv:2501.01945](https://arxiv.org/abs/2501.01945). The current revised manuscript is titled *Cold-Start Recommendation and Personalization in the Era of LLMs: A Comprehensive Survey and Roadmap*. The citation below retains the title of the public arXiv record until that record is updated.

🎓 **News:** [IEEE BigData 2026 tutorial: Cold-Start Recommendation: A Knowledge-Centric Perspective](https://yuanchenbei.github.io/tutorial/bigdata2026/) (December 14, 2026, 14:00–16:00 MST, Phoenix).

*Continuously updating!*

🤗 Contributions and corrections are welcome. Please provide a primary paper link and explain the cold-start setting or the relevance to personalization.

**Catalog snapshot: December 6, 2026. 369 unique research works.** Both views below list the same works once each. Surveys and tool links are separate and are not counted as additional research works.

## Contents

- **Browse by year:** [2026](#year-2026) · [2025](#year-2025) · [2024](#year-2024) · [2023](#year-2023) · [2022](#year-2022) · [2021](#year-2021) · [2020](#year-2020) · [2019](#year-2019) · [2018](#year-2018) · [2017](#year-2017) · [2016](#year-2016) · [2015](#year-2015) · [2013](#year-2013) · [2011](#year-2011) · [2001](#year-2001)
- [Browse the full taxonomy](#taxonomy-tree)
- [Papers by category](#papers-by-category)
- [Surveys](#survey-papers) · [Tools](#open-source-toolkit) · [Citation](#citation)

<a id="taxonomy-tree"></a>
## Taxonomy tree

The first four branches follow the manuscript. Broader personalization and evaluation resources are browsing extensions, not additional knowledge scopes. The semantic-ID branch also includes related generative architectures; an LLM is not implied by tokenization or a Transformer alone.

- **Content Features**
  - Data-Incomplete Learning
    - [🚩 Robust Co-Training](#category-c-robust)
    - [🚩 Knowledge Alignment](#category-c-align)
    - [🚩 Cold Exploration](#category-c-explore)
    - [🚩 Feature Similarity Measurement](#category-c-sim)
    - [🚩 Generative Completion and Uncertainty](#category-c-generate)
  - Data-Efficient Learning
    - [🚩 Meta-Learning Optimization](#category-c-meta_opt)
    - [🚩 Meta-Task Utilization](#category-c-meta_task)
    - [🚩 Meta-Embedding Initialization](#category-c-meta_init)
    - [🚩 Sequential Meta-Learning](#category-c-meta_seq)
- **Graph Relations**
  - Interaction Graph Enhancement
    - [🚩 Supplementary Graph Relation](#category-g-supp)
    - [🚩 Homophily Network Relation](#category-g-homo)
  - Graph Relation Extension
    - [🚩 Heterogeneous Graph Relation](#category-g-hetero)
    - [🚩 Attributed Graph Relation](#category-g-attr)
    - [🚩 Knowledge Graph Relation](#category-g-kg)
  - Graph Aggregator Improvement
    - [🚩 Aggregation Scope Expansion](#category-g-scope)
    - [🚩 Information Aggregator Augmentation](#category-g-aggregator)
- **Domain Information**
  - Domain Knowledge Transfer
    - [🚩 Embedding Mapping](#category-d-mapping)
    - [🚩 Heterogeneous Connection](#category-d-connection)
    - [🚩 Learning Process](#category-d-process)
  - Domain Distribution Alignment
    - [🚩 Collaborative Filtering Alignment](#category-d-cf_align)
    - [🚩 Auxiliary Feature Alignment](#category-d-feature_align)
  - Domain-Invariant Representation Learning
    - [🚩 Disentangled Representation](#category-d-disentangle)
    - [🚩 Fusing Representation](#category-d-fuse)
- **World Knowledge from LLMs**
  - LLMs as the Recommender System
    - [🚩 Prompting LLMs for Recommendation](#category-l-prompt)
    - [🚩 Efficient Tuning LLMs for Recommendation](#category-l-tune)
    - [🚩 Reasoning and Post-training](#category-l-reason)
  - LLMs as the Knowledge Enhancer: Representation Enhancement
    - [🚩 Modality-Enhanced Representation](#category-l-modality)
    - [🚩 Domain-Enhanced Representation](#category-l-domain)
    - [🚩 Semantic Identifiers and Generative Recommendation](#category-l-semantic)
  - LLMs as the Knowledge Enhancer: Relation Augmentation
    - [🚩 Behavior Simulation](#category-l-simulation)
    - [🚩 External Relation Supplement](#category-l-relations)
    - [🚩 Agentic Recommendation and User Simulation](#category-l-agent)
- **Broader Personalization**
  - Cold or Sparse User Adaptation
    - [🚩 Preference Elicitation and Interactive Adaptation](#category-p-elicit)
    - [🚩 Few-Shot Model and Reward Adaptation](#category-p-adapt)
    - [🚩 Profiles and Memory Transfer](#category-p-memory)
    - [🚩 Personalization Benchmarks](#category-p-benchmark)
- **Evaluation and Resources**
  - Protocols and Deployment
    - [🚩 Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval)

## Papers by year

Newest cited version first. When only a year is known, the entry follows precisely dated entries from that year; no month or day is invented.


<a id="year-2026"></a>
### 2026

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-91b4530e1454"></a>(TOIS 2026) **[Filtering LLM-Synthesized Data for Cold-Start Recommendation: A Progressive Influence Function Approach](https://doi.org/10.1145/3849805)**. [Behavior Simulation](#category-l-simulation).
  Progressive influence filtering removes harmful LLM-synthesized cold-start training examples.

- <a id="year-p-cc2517313118"></a>(arXiv 2026) **[Beyond Covers and Titles: Evidence-First Ranking for Robust Cold-Start Recommendation](https://arxiv.org/abs/2611.26249)**. [Robust Co-Training](#category-c-robust).
  Body evidence and bounded packaging residuals defend cold-video ranking against manipulative edits.

- <a id="year-p-b6270127536b"></a>(TOIS 2026) **[MDCD: Meta-Learning Driven Conditional Diffusion for User Cold-Start in Conversational Recommendation](https://doi.org/10.1145/3844506)**. [Generative Completion and Uncertainty](#category-c-generate).
  Conditional diffusion with meta-learning adapts conversational recommendations to new users.

- <a id="year-p-4bb57bd5dcec"></a>(TKDE 2026) **[Towards Practical Large-scale Dynamical Heterogeneous Graph Embedding: Cold-start Resilient Recommendation](https://doi.org/10.1109/tkde.2026.3728237)**. [arXiv](https://arxiv.org/abs/2512.13120). [Information Aggregator Augmentation](#category-g-aggregator).
  Scalable graph transformers and lightweight incremental embeddings incorporate new entities.

- <a id="year-p-3249dfdae469"></a>(TOIS 2026) **[MDiffFR: Modality-Guided Diffusion Generation for Cold-start Items in Federated Recommendation](https://doi.org/10.1145/3843228)**. [arXiv](https://arxiv.org/abs/2512.24715). [Generative Completion and Uncertainty](#category-c-generate).
  Modality-guided diffusion generates cold-item embeddings in federated recommendation.

- <a id="year-p-e5265d8a23cd"></a>(arXiv 2026) **[Bridging the Topological Divide: Dual-Branch Graph Distillation with Semantic Priors for Robust Cold-Start Recommendation](https://arxiv.org/abs/2610.19578)**. [Knowledge Alignment](#category-c-align).
  A semantic student distills graph-teacher representations and calibrates new-item embedding norms.

- <a id="year-p-bb0a908e365a"></a>(arXiv 2026) **[Online LLM Personalization from Pairwise Preferences Across Users](https://arxiv.org/abs/2610.17203)**. [Code](https://github.com/RoGy-Labs/tutorduel-code). [Preference Elicitation and Interactive Adaptation](#category-p-elicit). **Personalization extension**.
  Contextual dueling bandits start without preference data and share learned priors across new users.

- <a id="year-p-276fe8d04bcf"></a>(EMNLP Findings 2026) **[GMTRouter: Personalized LLM Router over Multi-turn User Interactions](https://arxiv.org/abs/2511.08590)**. [Code](https://github.com/ulab-uiuc/GMTRouter). [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Inductive multi-turn preference graphs enable few-shot LLM routing for new users.

- <a id="year-p-956e80a614e7"></a>(arXiv 2026) **[Challenges and Solutions for Bandits in the Wild: Warm-Started Mixture Bandits for Cross-Cohort Slate Recommendation](https://arxiv.org/abs/2609.37800)**. [Cold Exploration](#category-c-explore).
  Transfers cohort priors into Thompson sampling for sparse new-user slate recommendation.

- <a id="year-p-d0675422ec7a"></a>(RecSys 2026) **[Bootstrapping Conversational Recommendation Agents At Spotify: Synthetic Data Generation and Self-Improvement Loops](https://doi.org/10.1145/3773078.3831910)**. [arXiv](https://arxiv.org/abs/2609.30297). [Agentic Recommendation and User Simulation](#category-l-agent).
  Bootstraps conversational music recommendation agents from synthetic interactions.

- <a id="year-p-8bed52fbe9d2"></a>(RecSys 2026) **[Predicting Custom-Feed Returns for New Bluesky Posts: A Prospective Study](https://doi.org/10.1145/3773078.3841263)**. [arXiv](https://arxiv.org/abs/2608.13874). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Evaluates routing newly published posts to customized feeds.

- <a id="year-p-e849b79f9f14"></a>(RecSys 2026) **[Learning Sparse Representations of Multimodal Content for Enhanced Cold Item Recommendation](https://doi.org/10.1145/3773078.3831760)**. [arXiv](https://arxiv.org/abs/2607.17184). [Knowledge Alignment](#category-c-align).
  Learns sparse multimodal content representations for cold-item recommendation.

- <a id="year-p-d50bbc0ee5e3"></a>(RecSys 2026) **[GenPage: Towards End-to-End Generative Homepage Construction at Netflix](https://doi.org/10.1145/3773078.3831915)**. [arXiv](https://arxiv.org/abs/2606.31031). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Generative page recommendation includes cold-start item generalization.

- <a id="year-p-6eab0608b78d"></a>(RecSys 2026) **[Towards Generalizable and Efficient Large-Scale Generative Recommenders](https://doi.org/10.1145/3773078.3831905)**. [arXiv](https://arxiv.org/abs/2605.23312). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Generative retrieval combines semantic item representations and collaborative masking for generalization.

- <a id="year-p-d516babdd552"></a>(RecSys 2026) **[IDProxy: CTR Prediction with Multimodal LLMs for Cold-Start Recommendation at Xiaohongshu](https://doi.org/10.1145/3773078.3831874)**. [arXiv](https://arxiv.org/abs/2603.01590). [Modality-Enhanced Representation](#category-l-modality).
  Multimodal LLM representations act as ID proxies for cold-item CTR prediction.

- <a id="year-p-37bb375fb9c8"></a>(ECML PKDD 2026) **[DiffCold: A Diffusion-based Generative Model for Cold-Start Item Recommendation](https://doi.org/10.1007/978-3-032-37670-1_10)**. [arXiv](https://arxiv.org/abs/2606.12245). [Generative Completion and Uncertainty](#category-c-generate).
  Content-conditioned diffusion reconstructs collaborative representations; diffusion itself is not an LLM.

- <a id="year-p-1482127ef61f"></a>(arXiv 2026) **[Personalized and Multi-View Representation for Federated Cold-Start Recommendation](https://arxiv.org/abs/2608.27826)**. [Feature Similarity Measurement](#category-c-sim).
  Attribute-driven multi-view representations for federated cold-item recommendation.

- <a id="year-p-c56f828bcfd9"></a>(TOIS 2026) **[Synergizing Large Language Model and Knowledge Graph for Cold-Start Recommendation](https://doi.org/10.1145/3830081)**. [Behavior Simulation](#category-l-simulation).
  Knowledge-graph grounding and LLM representations jointly generate cold-item interactions.

- <a id="year-p-f32d7352577d"></a>(arXiv 2026) **[Multimedia Asset Personalization via Multimodal Embeddings at Netflix](https://arxiv.org/abs/2608.18322)**. [Feature Similarity Measurement](#category-c-sim).
  Foundation-model multimedia features address new-title and asset cold start.

- <a id="year-p-6e4abb7c0e5b"></a>(KDD 2026) **[Denoising Implicit Feedback for Cold-start Recommendation](https://doi.org/10.1145/3770855.3818367)**. [arXiv](https://arxiv.org/abs/2606.19658). [Robust Co-Training](#category-c-robust).
  Denoises content-derived implicit feedback for cold-start items.

- <a id="year-p-3e70357c217f"></a>(KDD 2026) **[SetLLM: Set Large Language Model for Cold-Start Item Recommendation](https://doi.org/10.1145/3770855.3817707)**. [Behavior Simulation](#category-l-simulation).
  LLM set generation creates interaction subsets for cold items, refined by preference optimization.

- <a id="year-p-2e68c691837c"></a>(arXiv 2026) **[LLM-Derived Priors for Thompson Sampling in Cold-Start Comment Recommendation](https://arxiv.org/abs/2608.03382)**. [Modality-Enhanced Representation](#category-l-modality).
  LLM-derived semantic priors initialize a cold-comment bandit.

- <a id="year-p-0f03675c8047"></a>(arXiv 2026) **[Learning to Adapt Cross-Domain Preferences via Meta-LoRA for LLM Personalization](https://arxiv.org/abs/2608.12389)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Meta-learned LoRA transfers preferences to sparsely observed users across domains.

- <a id="year-p-7fa288e08607"></a>(arXiv 2026) **[EviRec: Continual Evidence Learning for Dual Cold-Start POI Recommendation](https://arxiv.org/abs/2609.20313)**. [Feature Similarity Measurement](#category-c-sim).
  Candidate-specific reliability gates combine mobility, memory, and lifecycle evidence for new users and POIs.

- <a id="year-p-1369f09000d2"></a>(arXiv 2026) **[VaLiDRec: Variable-Length LLM-Aligned Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2607.25209)**. [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Variable-length LLM-aligned semantic IDs support zero-shot cold items.

- <a id="year-p-a4d145b0cabc"></a>(TORS 2026) **[Adopting State-of-the-Art Pretrained Audio Representations for Music Recommender Systems](https://doi.org/10.1145/3808222)**. [arXiv](https://arxiv.org/abs/2604.23077). [Feature Similarity Measurement](#category-c-sim).
  Compares pretrained audio representations for warm and cold music recommendation.

- <a id="year-p-4bf6577d383d"></a>(arXiv 2026) **[Can Generative Recommendation Reach Cold Items? A Temporal Perspective on Semantic-ID Generation](https://arxiv.org/abs/2607.21101)**. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Tests whether semantic-ID generative retrieval can reach temporally held-out cold items.

- <a id="year-p-6f2ee18d7cf1"></a>(SIGIR 2026) **[Beyond Item IDs: Scaling Short-Form-Video Recommendation via Semantic-Native Long Sequence Modeling](https://doi.org/10.1145/3805712.3808503)**. [arXiv](https://arxiv.org/abs/2606.07546). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Semantic-native generative recommendation shares prefixes across new short videos; related generative architecture.

- <a id="year-p-85689d102bc8"></a>(SIGIR 2026) **[Sparse Contrastive Learning for Content-Based Cold Item Recommendation](https://doi.org/10.1145/3805712.3809975)**. [arXiv](https://arxiv.org/abs/2604.12990). [Feature Similarity Measurement](#category-c-sim).
  Purely content-based sparse contrastive similarity for cold items, without collaborative alignment.

- <a id="year-p-ed31d76d268d"></a>(SIGIR 2026) **[GenRecEdit: Adapting Model Editing for Generative Recommendation with Cold-Start Items](https://doi.org/10.1145/3805712.3809662)**. [arXiv](https://arxiv.org/abs/2603.14259). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Model editing incorporates previously unseen items into a generative recommender.

- <a id="year-p-499fd6b0e0f1"></a>(SIGIR 2026) **[SplitLight: An Exploratory Toolkit for Recommender Systems Datasets and Splits](https://doi.org/10.1145/3805712.3808631)**. [arXiv](https://arxiv.org/abs/2602.19339). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Toolkit explicitly supports and diagnoses cold-start dataset splits.

- <a id="year-p-6778aa4edd2c"></a>(SIGIR 2026) **[ItemRAG: Item-Based Retrieval-Augmented Generation for LLM-Based Recommendation](https://doi.org/10.1145/3805712.3809942)**. [arXiv](https://arxiv.org/abs/2511.15141). [Code](https://github.com/kswoo97/ItemRAG). [Prompting LLMs for Recommendation](#category-l-prompt).
  Item-level retrieval combines semantics and co-purchases to support cold candidates.

- <a id="year-p-95865b81ca40"></a>(SIGIR 2026) **[Universal Item Tokenization for Transferable Generative Recommendation](https://doi.org/10.1145/3805712.3809720)**. [arXiv](https://arxiv.org/abs/2504.04405). [Semantic Identifiers and Generative Recommendation](#category-l-semantic). **Related context**.
  Multimodal universal tokenization transfers across recommendation domains.

- <a id="year-p-435051fa9de4"></a>(SIGIR 2026) **[Differentiable Semantic ID for Generative Recommendation](https://doi.org/10.1145/3805712.3809641)**. [arXiv](https://arxiv.org/abs/2601.19711). [Code](https://github.com/junchen-fu/DIGER). [Semantic Identifiers and Generative Recommendation](#category-l-semantic). **Related context**.
  Differentiable semantic indexing is related generative methodology; the author repository documents a gradient fix.

- <a id="year-p-2fcab1016089"></a>(ACL Findings 2026) **[ReasonRec: A Reasoning-Augmented Multimodal Agent for Unified Recommendation](https://doi.org/10.18653/v1/2026.findings-acl.391)**. [arXiv](https://arxiv.org/abs/2606.28357). [Reasoning and Post-training](#category-l-reason).
  Multimodal reasoning and curriculum learning target cold and long-tail recommendation.

- <a id="year-p-0c396396f75e"></a>(ACL 2026) **[PRISP: Privacy-Safe Few-Shot Personalization via Lightweight Adaptation](https://doi.org/10.18653/v1/2026.acl-long.1146)**. [arXiv](https://arxiv.org/abs/2601.06471). [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Task-aware LoRA anchors adapt to a few private user examples without sharing user-specific parameters.

- <a id="year-p-c22796b15d68"></a>(arXiv 2026) **[Diagnosing and Mitigating Retrieval Bottlenecks in LLM-Based Cold-Start Recommendation](https://arxiv.org/abs/2606.29947)**. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Diagnoses retrieval bottlenecks and fusion in LLM-based cold-start ranking.

- <a id="year-p-2610de18f291"></a>(arXiv 2026) **[ZIPP:Zero-shot Image Personalization from Personas](https://arxiv.org/abs/2606.08841)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Zero-shot persona conditioning personalizes image generation without user-specific training.

- <a id="year-p-7bbc1dd5c20c"></a>(UMAP 2026) **[Leveraging Artist Catalogs for Cold-Start Music Recommendation](https://doi.org/10.1145/3774935.3806178)**. [arXiv](https://arxiv.org/abs/2604.07090). [Feature Similarity Measurement](#category-c-sim).
  Artist-catalog information supports semi-cold music recommendation.

- <a id="year-p-01e8346fe478"></a>(arXiv 2026) **[PaperFlow: Profiling, Recommending, and Adapting Across Daily Paper Streams](https://arxiv.org/abs/2606.07454)**. [Agentic Recommendation and User Simulation](#category-l-agent).
  Adaptive paper recommendation agent evaluated with simulated users and cold-start profiles.

- <a id="year-p-def6634118bd"></a>(arXiv 2026) **[Mind the Gap: Bridging Behavioral Silos with LLMs in Multi-Vertical Recommendations](https://arxiv.org/abs/2606.06779)**. [Domain-Enhanced Representation](#category-l-domain).
  LLM retrieval-augmented features transfer restaurant preferences to new retail verticals.

- <a id="year-p-199f6f07221c"></a>(arXiv 2026) **[Bridging the Semantic-Collaborative Gap: An Asymmetric Graph Architecture for Cold-Start Item Recommendation](https://arxiv.org/abs/2606.06225)**. [Information Aggregator Augmentation](#category-g-aggregator).
  Asymmetric graph propagation supports content-based cold-item serving.

- <a id="year-p-d26cc3c1cb37"></a>(arXiv 2026) **[Bridging Short Videos and Live Streams: Reasoning-Guided Multimodal LLMs for Cross-Domain Representation Learning](https://arxiv.org/abs/2606.04448)**. [Domain-Enhanced Representation](#category-l-domain).
  Reasoning language models transfer short-video preferences to livestreams.

- <a id="year-p-d7f319d10529"></a>(TOIS 2026) **[Divide-and-Conquer: Cold-Start Bundle Recommendation via Mixture of Diffusion Experts](https://doi.org/10.1145/3799250)**. [arXiv](https://arxiv.org/abs/2505.05035). [Generative Completion and Uncertainty](#category-c-generate).
  Diffusion experts generate missing views of cold bundles.

- <a id="year-p-81ccb2696144"></a>(arXiv 2026) **[FLUID: From Ephemeral IDs to Multimodal Semantic Codes for Industrial-Scale Livestreaming Recommendation](https://arxiv.org/abs/2605.21832)**. [Fusing Representation](#category-d-fuse).
  Joint short-video/livestream multimodal training produces shared codes for ephemeral cold rooms; no LLM inference claim.

- <a id="year-p-b0942da79212"></a>(ICDE 2026) **[User-Adaptive Meta-Learning for Cold-Start Medication Recommendation with Uncertainty Filtering](https://doi.org/10.1109/icde65706.2026.00298)**. [arXiv](https://arxiv.org/abs/2601.22820). [Meta-Learning Optimization](#category-c-meta_opt).
  Uncertainty filtering improves adaptation to sparsely observed medication users.

- <a id="year-p-e952e2a95537"></a>(arXiv 2026) **[Sparse Personalized Text Generation with Multi-Trajectory Reasoning](https://arxiv.org/abs/2604.24996)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Multiple reasoning trajectories exploit sparse personal contexts for personalized text generation.

- <a id="year-p-651450827ef7"></a>(arXiv 2026) **[LLM-HYPER: Generative CTR Modeling for Cold-Start Ad Personalization via LLM-Based Hypernetworks](https://arxiv.org/abs/2604.12096)**. [Reasoning and Post-training](#category-l-reason).
  Language-model hypernetworks generate CTR parameters for new ads with few-shot reasoning.

- <a id="year-p-952265306b05"></a>(WWW 2026) **[S2CDR: Smoothing-Sharpening Process Model for Cross-Domain Recommendation](https://doi.org/10.1145/3774904.3792189)**. [arXiv](https://arxiv.org/abs/2603.02725). [Embedding Mapping](#category-d-mapping).
  Graph differential smoothing and sharpening recover representations for cross-domain cold users.

- <a id="year-p-e52844578ebb"></a>(WWW 2026) **[AlphaFree: Recommendation Free from Users, IDs, and GNNs](https://doi.org/10.1145/3774904.3792355)**. [arXiv](https://arxiv.org/abs/2603.02653). [Modality-Enhanced Representation](#category-l-modality). **Related context**.
  Pretrained language representations replace IDs and support user-free inference; related generalization mechanism.

- <a id="year-p-a52e2d5f3bff"></a>(WWW 2026) **[COINS: SemantiC Ids Enhanced COLd Item RepresentatioN for Click-through Rate Prediction in E-commerce Search](https://doi.org/10.1145/3774904.3792902)**. [arXiv](https://arxiv.org/abs/2510.12604). [Knowledge Alignment](#category-c-align).
  Residual and product quantization align semantic codes with collaborative signals for cold-item CTR; not necessarily an LLM.

- <a id="year-p-300055c18b42"></a>(arXiv 2026) **[Context-Aware Disentanglement for Cross-Domain Sequential Recommendation: A Causal View](https://arxiv.org/abs/2604.07992)**. [Disentangled Representation](#category-d-disentangle). **Related context**.
  Disentangles causal context across domains to address sparse transfer; strict cold-start evidence is not assumed.

- <a id="year-p-d30c8a9e419f"></a>(arXiv 2026) **[Leveraging LLMs and Heterogeneous Knowledge Graphs for Persona-Driven Session-Based Recommendation](https://arxiv.org/abs/2604.06928)**. [External Relation Supplement](#category-l-relations).
  LLM personas augment heterogeneous knowledge relations for sparse session recommendation.

- <a id="year-p-8e989b1635e5"></a>(arXiv 2026) **[Agent4POI: Agentic Context-Conditioned Affordance Reasoning for Multimodal Point-of-Interest Recommendation](https://arxiv.org/abs/2605.15203)**. [Agentic Recommendation and User Simulation](#category-l-agent).
  Agent-based contextual affordance reasoning for cold POIs.

- <a id="year-p-80297ca33147"></a>(arXiv 2026) **[Jump Start or False Start? A Theoretical and Empirical Evaluation of LLM-initialized Bandits](https://arxiv.org/abs/2604.02527)**. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Audits misalignment of LLM-generated preference priors in cold-start bandits.

- <a id="year-p-9c312e7b36bf"></a>(COLM 2026) **[Uncertainty-Aware Variational Reward Factorization via Probabilistic Preference Bases for LLM Personalization](https://arxiv.org/abs/2604.00997)**. *Accepted, author-reported*. [Code](https://github.com/Gyu-Seok-Lee/VRF_COLM26). [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Variational preference distributions and probabilistic reward bases generalize under scarce feedback and unseen users.

- <a id="year-p-afc1a25cb6e9"></a>(arXiv 2026) **[Cold-Starts in Generative Recommendation: A Reproducibility Study](https://arxiv.org/abs/2603.29845)**. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Reproducibility study of generative recommendation under cold-start protocols.

- <a id="year-p-19a71398f16d"></a>(AAAI 2026) **[M^2VAE: Multi-Modal Multi-View Variational Autoencoder for Cold-start Item Recommendation](https://doi.org/10.1609/aaai.v40i17.38501)**. [arXiv](https://arxiv.org/abs/2508.00452). [Code](https://github.com/chuanhe1999/M2VAE). [Generative Completion and Uncertainty](#category-c-generate).
  Multi-view variational generation and expert fusion model cold-item modalities.

- <a id="year-p-43392f1b18c2"></a>(arXiv 2026) **[Breaking User-Centric Agency: A Tri-Party Framework for Agent-Based Recommendation](https://arxiv.org/abs/2603.10673)**. [Code](https://github.com/Marfekey/TriRec). [Agentic Recommendation and User Simulation](#category-l-agent). **Related context**.
  User, item, and platform agents coordinate recommendation; exposure of new items is a motivation.

- <a id="year-p-fca8b23b690c"></a>(arXiv 2026) **[PinCLIP: Large-scale Foundational Multimodal Representation at Pinterest](https://arxiv.org/abs/2603.03544)**. [Knowledge Alignment](#category-c-align).
  Aligns vision-language representations with recommendation neighbors for fresh Pinterest content.

- <a id="year-p-996d5c2cc263"></a>(arXiv 2026) **[Trinity: A Scenario-Aware Recommendation Framework for Large-Scale Cold-Start Users](https://arxiv.org/abs/2603.00502)**. [Learning Process](#category-d-process).
  Combines transferred features, architecture, and stable updates for new users in a newly launched scenario.

- <a id="year-p-cbada32414e5"></a>(arXiv 2026) **[Turning Semantics into Topology: LLM-Driven Attribute Augmentation for Collaborative Filtering](https://arxiv.org/abs/2602.21099)**. [External Relation Supplement](#category-l-relations).
  LLM attribute generation augments graph topology for sparse and cold recommendation.

- <a id="year-p-fba1c02f00cd"></a>(WSDM 2026) **[EpicCBR: Item-Relation-Enhanced Dual-Scenario Contrastive Learning for Cold-Start Bundle Recommendation](https://doi.org/10.1145/3773966.3777993)**. [arXiv](https://arxiv.org/abs/2602.11680). [Code](https://github.com/alexlovecoding/EpicCBR). [Supplementary Graph Relation](#category-g-supp).
  Adds item relations and dual-scenario contrastive objectives for cold bundles.

- <a id="year-p-2044e620df13"></a>(WSDM 2026) **[Cold-Starting Podcast Ads and Promotions with Multi-Task Learning on Spotify](https://doi.org/10.1145/3773966.3779388)**. [arXiv](https://arxiv.org/abs/2601.02306). [Learning Process](#category-d-process).
  Cross-objective transfer bootstraps podcast-ad recommendation.

- <a id="year-p-bd24ea6e994a"></a>(WSDM 2026) **[Enhanced Cold-Start Sequential Recommendation with Causal Diffusion Preference Modeling](https://doi.org/10.1145/3773966.3778026)**. [Generative Completion and Uncertainty](#category-c-generate).
  Causal variables condition diffusion-generated preferences for cold sequential users.

- <a id="year-p-cff651d1c5f8"></a>(arXiv 2026) **[Cold-Start Personalization via Bayesian Adaptive Questioning](https://arxiv.org/abs/2602.15012)**. [Preference Elicitation and Interactive Adaptation](#category-p-elicit). **Personalization extension**.
  Bayesian adaptive questions infer new-user preferences without prior history.

- <a id="year-p-fb013bb2da30"></a>(arXiv 2026) **[Synthetic Interaction Data for Scalable Personalization in Large Language Models](https://arxiv.org/abs/2602.12394)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Related context**. **Personalization extension**.
  Synthetic personalized interactions improve prompt optimization under sparse preference signals; not a strict zero-history claim.

- <a id="year-p-38f5fd4e8d42"></a>(arXiv 2026) **[ChainRec: An Agentic Recommender Learning to Route Tool Chains for Diverse and Evolving Interests](https://arxiv.org/abs/2602.10490)**. [Agentic Recommendation and User Simulation](#category-l-agent).
  Tool-chain selection for agentic recommendation includes cold-start evaluation.

- <a id="year-p-393690c21243"></a>(arXiv 2026) **[Revisiting Content-Based Music Recommendation: Efficient Feature Aggregation from Large-Scale Music Models](https://arxiv.org/abs/2604.20847)**. [Code](https://github.com/zreach/TASTE). [Feature Similarity Measurement](#category-c-sim). **Related context**.
  Framework aggregates audio features for music recommendation, including cold-item use.

- <a id="year-p-4181eb5fd1e4"></a>(arXiv 2026) **[Diagnosing LLM-based Rerankers in Cold-Start Recommender Systems: Coverage, Exposure and Practical Mitigations](https://arxiv.org/abs/2604.16318)**. [Code](https://github.com/nikita-zmanovskiy/cold-start-algorithm). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Audits candidate coverage and exposure in LLM cold-start reranking.

- <a id="year-p-e77039901387"></a>(arXiv 2026) **[Reasoning-guided Collaborative Filtering with Language Models for Explainable Recommendation](https://arxiv.org/abs/2602.05544)**. [Reasoning and Post-training](#category-l-reason).
  Transfers collaborative knowledge into language-model reasoning for cold and zero-shot recommendation.

- <a id="year-p-492935773606"></a>(TKDD 2026) **[MESA: Plugin Meta-Modulation for Transformer-Based Cold-Start Sequential Recommendation](https://doi.org/10.1145/3788282)**. [Code](https://github.com/Mushroom-cat/MESA). [Sequential Meta-Learning](#category-c-meta_seq).
  Meta-modulation and interest experts adapt transformer recommenders to short new-user sequences.

- <a id="year-p-43253eba5f84"></a>(arXiv 2026) **[Dynamic Prior Thompson Sampling for Cold-Start Exploration in Recommender Systems](https://arxiv.org/abs/2602.00943)**. [Cold Exploration](#category-c-explore).
  Dynamic priors improve Thompson-sampling exploration of new items.

- <a id="year-p-4340ace2b9f3"></a>(arXiv 2026) **[Reasoning-Based Personalized Generation for Users with Sparse Data](https://arxiv.org/abs/2602.21219)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Graph-structured sparse user context supports personalized generation.

- <a id="year-p-f3470136232d"></a>(arXiv 2026) **[SemaCDR: LLM-Powered Transferable Semantics for Cross-Domain Sequential Recommendation](https://arxiv.org/abs/2604.09551)**. [Domain-Enhanced Representation](#category-l-domain).
  LLM semantic representations bridge recommendation domains.

- <a id="year-p-0dacb8067782"></a>(arXiv 2026) **[PULSE: Socially-Aware User Representation Modeling Toward Parameter-Efficient Graph Collaborative Filtering](https://arxiv.org/abs/2601.14720)**. [Homophily Network Relation](#category-g-homo). **Related context**.
  Social signals support recommendation for sparse or unseen user representations.

- <a id="year-p-6e275d6d77fe"></a>(CIKM Workshop 2026) **[OptiCover: A Scalable and Multi-Surface Framework for Cold-Start Visual Optimization under Semantic Constraints](https://arxiv.org/abs/2611.12727)**. *Accepted, author-reported*. [Feature Similarity Measurement](#category-c-sim).
  Frozen CLIP scoring and vision-language grounding for cold-start cover optimization.

- <a id="year-p-872fc9ee0cdb"></a>(ICAIF Workshop (MFMB, non-archival) 2026) **[INTENT: Out-of-Sample, Out-of-Time, and Cold-Start Evaluation on User Event Sequences](https://arxiv.org/abs/2611.13069)**. *Accepted, author-reported*. [Code](https://github.com/kthaisociety/intent). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Temporal and entity holdouts on user event sequences.

- <a id="year-p-83e2ee6efc55"></a>(NeurIPS 2026) **[Rethinking Semantic ID Construction for Generative Recommendation: SimHash with Parallel Decoding and Semantic Alignment](https://arxiv.org/abs/2610.07402)**. *Accepted, author-reported*. [Code](https://github.com/KevinC2015/Flash). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Semantic identifiers and parallel decoding; includes cold-item generalization. Related generative architecture, not evidence that every component uses an LLM.

- <a id="year-p-45e5bf3f8925"></a>(CIKM Workshop 2026) **[SCOUT: Supply-Aware Cold-Start Proactive Query Suggestion for Travel Search](https://arxiv.org/abs/2610.05619)**. *Accepted, author-reported*. [Agentic Recommendation and User Simulation](#category-l-agent). **Related context**.
  Bootstraps a proactive travel-query agent without query logs; system-level recommendation cold start.

- <a id="year-p-506c04372515"></a>(RecSys Workshop 2026) **[SwapRec: Warming Up Cold Items Through Training-Time Swaps](https://arxiv.org/abs/2609.00913)**. *Accepted, author-reported*. [Robust Co-Training](#category-c-robust).
  Training-time content-neighbor swapping improves cold-item generalization.

- <a id="year-p-191679af8e46"></a>(WISE 2026) **[MOTIF: Motivation-guided Topology Inference for Cold-start Multimodal Recommendation](https://arxiv.org/abs/2608.25381)**. *Accepted, author-reported*. [External Relation Supplement](#category-l-relations).
  LLMs extract motivations to reconstruct item relations.

- <a id="year-p-00dd185f3120"></a>(RecSys 2026) **[EGR: Embedding-Native Generative Retrieval with a Shared LLM](https://arxiv.org/abs/2607.23038)**. *Accepted, author-reported*. [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Embedding-native generative retrieval uses a shared language model for cold ads.

- <a id="year-p-70127b174e34"></a>(KDD 2026) **[PinEqualizer: Full Funnel Content Exploration and Debiasing System at Pinterest](https://arxiv.org/abs/2607.22518)**. *Accepted, author-reported*. [Cold Exploration](#category-c-explore).
  Full-funnel exploration improves exposure of newly arriving content.

- <a id="year-p-05483986190a"></a>(KDD Workshop 2026) **[Proximity Features: Privacy-Compliant Cold-Start Personalization at Airbnb](https://arxiv.org/abs/2607.12246)**. *Accepted, author-reported*. [Feature Similarity Measurement](#category-c-sim).
  Geographic aggregate proximity features provide signals for new users.

- <a id="year-p-06384c59994c"></a>(ACL Industry 2026) **[Intent-Driven Semantic ID Generation for Grounded Conversational News Recommendation](https://arxiv.org/abs/2605.07613)**. *Accepted, author-reported*. [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Intent and semantic-ID grounding support conversational news recommendation for profile-only users.

- <a id="year-p-8eaa67b0607c"></a>(ACL Industry 2026) **[IceBreaker for Conversational Agents: Breaking the First-Message Barrier with Personalized Starters](https://arxiv.org/abs/2604.18375)**. *Accepted, author-reported*. [Preference Elicitation and Interactive Adaptation](#category-p-elicit). **Related context**. **Personalization extension**.
  Initiates personalized conversations from existing user history; conversational context cold start, not zero-history users.

- <a id="year-p-010ede691bbf"></a>(SIGIR 2026) **[Well Begun is Half Done: Training-Free and Model-Agnostic Semantically Guaranteed User Representation Initialization for Multimodal Recommendation](https://arxiv.org/abs/2604.14839)**. *Accepted, author-reported*. [Feature Similarity Measurement](#category-c-sim).
  Semantic-guided initialization improves multimodal cold-start representations without a meta-learning claim.

- <a id="year-p-e02dc1c90e31"></a>(ICLR 2026) **[P-GenRM: Personalized Generative Reward Model with Test-time User-based Scaling](https://arxiv.org/abs/2602.12116)**. *Accepted, author-reported*. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Personalized generative reward chains use prototype transfer to generalize to new users with limited feedback.

- <a id="year-p-9eb1a328c010"></a>(KDD 2026) **[Hi-SAM: A Hierarchical Structure-Aware Multi-modal Framework for Large-Scale Recommendation](https://arxiv.org/abs/2602.11799)**. *Accepted, author-reported*. [Feature Similarity Measurement](#category-c-sim). **Related context**.
  Multimodal semantic tokenization improves sparse item representations; no LLM world-knowledge claim.

- <a id="year-p-a5807e9577e0"></a>(AAAI 2026) **[MoToRec: Sparse-Regularized Multimodal Tokenization for Cold-Start Recommendation](https://arxiv.org/abs/2602.11062)**. [Code](https://github.com/Camilla-jl/MoToRec). [Robust Co-Training](#category-c-robust).
  Multimodal tokenization and graph-enhanced robustness address missing interactions; semantic tokens alone do not make it an LLM method.

- <a id="year-p-3c7f931551f9"></a>(WWW 2026) **[VK-LSVD: A Large-Scale Industrial Dataset for Short-Video Recommendation](https://arxiv.org/abs/2602.04567)**. *Accepted, author-reported*. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval). **Related context**.
  Large-scale video data enable cold-start evaluation; dataset rather than a cold-start model.

- <a id="year-p-ce3013554c4e"></a>(SIGIR 2026) **[One Adapts to Any: Meta Reward Modeling for Personalized LLM Alignment](https://arxiv.org/abs/2601.18731)**. *Accepted, author-reported*. [Code](https://github.com/ModalityDance/MRM). [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Meta-learned reward-mixture weights adapt to unseen users from a few preferences.

- <a id="year-p-74e8f5dc7680"></a>(WWW 2026) **[LLM Reasoning for Cold-Start Item Recommendation](https://arxiv.org/abs/2511.18261)**. *Accepted, author-reported*. [Reasoning and Post-training](#category-l-reason).
  Fine-tuned LLM reasoning improves Netflix cold-item recommendation.

- <a id="year-p-6cd93d469ecf"></a>(ICLR 2026) **[PreferThinker: Reasoning-based Personalized Image Preference Assessment](https://arxiv.org/abs/2511.00609)**. *Accepted, author-reported*. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Predicts user preference profiles from a small reference-image set for personalized assessment.

- <a id="year-p-8717dbb906c2"></a>(ICML 2026) **[T-POP: Test-Time Personalization with Online Preference Feedback](https://arxiv.org/abs/2509.24696)**. *Accepted, author-reported*. [Preference Elicitation and Interactive Adaptation](#category-p-elicit). **Personalization extension**.
  Online pairwise feedback and dueling bandits personalize frozen-model decoding for new users.

- <a id="year-p-683ede13f000"></a>(ICLR 2026) **[Learning to summarize user information for personalized reinforcement learning from human feedback](https://arxiv.org/abs/2507.13579)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Learned summaries generalize personalized reward modeling to new users and topics.

- <a id="year-p-82b3eac2a1c4"></a>(AAAI 2026) **[RecCocktail: A Generalizable and Efficient Framework for LLM-Based Recommendation](https://arxiv.org/abs/2502.08271)**. *Accepted, author-reported*. [Code](https://github.com/1149722739/RecCocktail). [Efficient Tuning LLMs for Recommendation](#category-l-tune).
  Combines general and domain-specific LoRA modules for warm and cold recommendation.

- <a id="year-p-056e7f876e69"></a>(ICLR 2026) **[FSPO: Few-Shot Optimization of Synthetic Preferences Effectively Personalizes to Real Users](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2118ec72f6396c7e7bb2407e2d05eb4-Abstract-Conference.html)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Meta-learned reward functions infer personal preferences from a few examples; synthetic preferences are tested on real users.

<a id="year-2025"></a>
### 2025

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-03cda4eda7b9"></a>(arXiv 2025) **[Warmer for Less: A Cost-Efficient Strategy for Cold-Start Recommendations at Pinterest](https://arxiv.org/abs/2512.17277)**. [Robust Co-Training](#category-c-robust).
  Residual side features, score regularization, and mixup improve sparse fresh-content ranking at Pinterest.

- <a id="year-p-a29a5c7810ad"></a>(arXiv 2025) **[TAG-HGT: A Scalable and Cost-Effective Framework for Inductive Cold-Start Academic Recommendation](https://arxiv.org/abs/2601.02381)**. [External Relation Supplement](#category-l-relations).
  Offline language semantics and heterogeneous graph contrastive refinement support inductive new-scholar recommendation.

- <a id="year-p-295a8ecf3cb5"></a>(arXiv 2025) **[Towards Proactive Personalization through Profile Customization for Individual Users in Dialogues](https://arxiv.org/abs/2512.15302)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Sequential profile inference addresses initial user cold start in dialogue.

- <a id="year-p-e424e294d411"></a>(arXiv 2025) **[Do Reviews Matter for Recommendations in the Era of Large Language Models?](https://arxiv.org/abs/2512.12978)**. [Code](https://github.com/zhytk/RAREval-data-processing). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Evaluates review removal and distortion under sparse and cold-user conditions.

- <a id="year-p-081f69b935c8"></a>(arXiv 2025) **[Are Large Language Models Really Effective for Training-Free Cold-Start Recommendation?](https://arxiv.org/abs/2512.13001)**. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Controlled comparison of text embeddings and LLM reranking with no user interactions or task-specific training.

- <a id="year-p-8cc77482f505"></a>(arXiv 2025) **[Selecting User Histories to Generate LLM Users for Cold-Start Item Recommendation](https://arxiv.org/abs/2511.21989)**. [Behavior Simulation](#category-l-simulation).
  Reinforcement learning selects histories for LLM user simulation and cold-item data augmentation.

- <a id="year-p-42a7927c711f"></a>(arXiv 2025) **[MTA: A Merge-then-Adapt Framework for Personalized Large Language Model](https://arxiv.org/abs/2511.20072)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Shared meta-LoRAs and lightweight stacking support few-shot user personalization.

- <a id="year-p-f8c78c9713ce"></a>(arXiv 2025) **[PersonalizedRouter: Personalized LLM Routing via Graph-based User Preference Modeling](https://arxiv.org/abs/2511.16883)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Heterogeneous preference graphs adapt LLM routing to new users and models.

- <a id="year-p-d3f2e3b9754b"></a>(arXiv 2025) **[AdaRec: Adaptive Recommendation with LLMs via Narrative Profiling and Dual-Channel Reasoning](https://arxiv.org/abs/2511.07166)**. [Reasoning and Post-training](#category-l-reason).
  Narrative profiles and dual-channel reasoning enable few-shot recommendation.

- <a id="year-p-99ce6651c4f6"></a>(CIKM 2025) **[BiListing: Modality Alignment for Listings](https://doi.org/10.1145/3746252.3761577)**. [arXiv](https://arxiv.org/abs/2508.20396). [Modality-Enhanced Representation](#category-l-modality).
  Language and vision-language models align listing text and photos for cold inventory.

- <a id="year-p-11c793008dd8"></a>(CIKM 2025) **[Multi-modal Adaptive Mixture of Experts for Cold-start Recommendation](https://doi.org/10.1145/3746252.3760837)**. [arXiv](https://arxiv.org/abs/2508.08042). [Code](https://github.com/L2R-UET/MAMEX). [Feature Similarity Measurement](#category-c-sim).
  A gating network weights modality-specific experts for cold items.

- <a id="year-p-de91fb42cd21"></a>(CIKM 2025) **[Harnessing Light for Cold-Start Recommendations: Leveraging Epistemic Uncertainty to Enhance Performance in User-Item Interactions](https://doi.org/10.1145/3746252.3760793)**. [arXiv](https://arxiv.org/abs/2502.16256). [Code](https://github.com/EsiksonX/CREU). [Generative Completion and Uncertainty](#category-c-generate).
  Epistemic uncertainty measures and improves knowledge use in cold-start generation.

- <a id="year-p-fc5542bf9031"></a>(CIKM 2025) **[PAnDA: Combating Negative Augmentation via Large Language Models for User Cold-Start Recommendations](https://doi.org/10.1145/3746252.3761080)**. [Behavior Simulation](#category-l-simulation).
  Preference-aligned generation and downstream-model-aware adaptation suppress harmful cold-user augmentation.

- <a id="year-p-3ae2b2e00204"></a>(CIKM 2025) **[Meta-Adaptive Network for Effective Cold-Start Recommendation via Warm-Aware Representation Learning](https://doi.org/10.1145/3746252.3761508)**. [Meta-Learning Optimization](#category-c-meta_opt).
  A meta-adaptive warm-aware representation model addresses cold-start recommendation.

- <a id="year-p-ebd301962460"></a>(CIKM 2025) **[MI4Rec: Pretrained Language Model based Cold-Start Recommendation with Meta-Item Embeddings](https://doi.org/10.1145/3746252.3761313)**. [Code](https://github.com/zhengzaiyi/MI4Rec). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Meta-item tokens aggregated by an LLM encoder generalize to newly introduced items.

- <a id="year-p-2cec12df4891"></a>(arXiv 2025) **[Pairwise and Attribute-Aware Decision Tree-Based Preference Elicitation for Cold-Start Recommendation](https://arxiv.org/abs/2510.27342)**. [Cold Exploration](#category-c-explore).
  Pairwise and attribute-aware questions elicit preferences from new users.

- <a id="year-p-7f40df65a51d"></a>(ECAI 2025) **[Dynamic Task-Adaptive Meta Optimization for Cold-Start Recommendation](https://doi.org/10.3233/faia250924)**. [Meta-Task Utilization](#category-c-meta_task).
  Dynamic user clustering and task-adaptive gradient aggregation personalize cold-start adaptation.

- <a id="year-p-c1490a658992"></a>(arXiv 2025) **[Do We Really Need SFT? Prompt-as-Policy over Knowledge Graphs for Cold-start Next POI Recommendation](https://arxiv.org/abs/2510.08012)**. [Prompting LLMs for Recommendation](#category-l-prompt).
  A bandit chooses knowledge-graph evidence for frozen-LLM prompting on inactive POI users.

- <a id="year-p-c23ed517fa3a"></a>(TETCI 2025) **[Embedding Guarantor: Knowledge-Enhanced Graph Learning for New Item Cold-Start Recommendation](https://doi.org/10.1109/tetci.2024.3516087)**. [Knowledge Graph Relation](#category-g-kg).
  Knowledge-graph semantics support guaranteed embeddings and gated aggregation for new items.

- <a id="year-p-3bb9f9964504"></a>(arXiv 2025) **[PrefDisco: Benchmarking Proactive Personalized Reasoning](https://arxiv.org/abs/2510.00177)**. [Personalization Benchmarks](#category-p-benchmark). **Personalization extension**.
  Tests proactive preference elicitation and reasoning with no prior user history.

- <a id="year-p-93d3633fe1fd"></a>(arXiv 2025) **[From Personal to Collective: On the Role of Local and Global Memory in LLM Personalization](https://arxiv.org/abs/2509.23767)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Local and collective memory supply information for users with little history.

- <a id="year-p-0117bdd42c9f"></a>(arXiv 2025) **[Purely Semantic Indexing for LLM-based Generative Recommendation and Retrieval](https://arxiv.org/abs/2509.16446)**. [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Unique purely semantic identifiers improve generative recommendation, including cold items.

- <a id="year-p-a6583cdd8f75"></a>(TOIS 2025) **[C2lRec: Causal Contrastive Learning for User Cold-start Recommendation with Social Variables](https://doi.org/10.1145/3711858)**. [Homophily Network Relation](#category-g-homo).
  Causal variables from social neighbors substitute for missing new-user histories.

- <a id="year-p-3d20432bdb44"></a>(TOIS 2025) **[Dual-Adaptive Update Strategies-Enhanced Meta-Optimization for User Cold-Start Recommendation](https://doi.org/10.1145/3746634)**. [Code](https://github.com/XuHao-bit/DAUS). [Meta-Learning Optimization](#category-c-meta_opt).
  Task-adaptive update objectives and hyperparameters improve few-shot user optimization.

- <a id="year-p-8c2d62bd0510"></a>(RecSys 2025) **[On Inherited Popularity Bias in Cold-Start Item Recommendation](https://doi.org/10.1145/3705328.3748035)**. [arXiv](https://arxiv.org/abs/2510.11402). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Measures inherited popularity bias in cold-item recommenders and proposes mitigation.

- <a id="year-p-291e31b6fdd8"></a>(RecSys 2025) **[Recommendation Is a Dish Better Served Warm](https://doi.org/10.1145/3705328.3759331)**. [arXiv](https://arxiv.org/abs/2508.07856). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Systematically varies interaction thresholds to examine the cold/warm boundary.

- <a id="year-p-de1039b565c9"></a>(RecSys 2025) **[Let It Go? Not Quite: Addressing Item Cold Start in Sequential Recommendations with Content-Based Initialization](https://doi.org/10.1145/3705328.3748038)**. [arXiv](https://arxiv.org/abs/2507.19473). [Robust Co-Training](#category-c-robust).
  Small trainable deltas preserve content-based initialization for cold items.

- <a id="year-p-10e14d243355"></a>(RecSys 2025) **[Item-centric Exploration for Cold Start Problem](https://doi.org/10.1145/3705328.3748113)**. [arXiv](https://arxiv.org/abs/2507.09423). [Cold Exploration](#category-c-explore).
  Bayesian item-centric controls find an audience for newly introduced content.

- <a id="year-p-9dc08ae1cedd"></a>(arXiv 2025) **[Modeling User Preferences as Distributions for Optimal Transport-Based Cross-Domain Recommendation under Non-Overlapping Settings](https://arxiv.org/abs/2508.16210)**. [Code](https://github.com/XiaoZY2000/dup-ot). [Auxiliary Feature Alignment](#category-d-feature_align).
  Optimal transport aligns distributions of review-based preferences without overlapping users.

- <a id="year-p-0fdbd786639c"></a>(TKDD 2025) **[Causal Meta-learning with Multi-view Graphs for Cold-start Recommendation](https://doi.org/10.1145/3732943)**. [Supplementary Graph Relation](#category-g-supp).
  Multi-view item graphs provide relational knowledge to a causal adaptive meta-learner.

- <a id="year-p-1d42c0c3938e"></a>(arXiv 2025) **[Privacy Preserving Inference of Personalized Content for Out of Matrix Users](https://arxiv.org/abs/2508.14905)**. [Heterogeneous Graph Relation](#category-g-hetero).
  Inductive graphs and text review features model unseen out-of-matrix users.

- <a id="year-p-57bbea766ccf"></a>(arXiv 2025) **[Maximum Impact with Fewer Features: Efficient Feature Selection for Cold-Start Recommenders through Collaborative Importance Weighting](https://arxiv.org/abs/2508.06455)**. [Feature Similarity Measurement](#category-c-sim).
  Collaborative importance selects a compact set of auxiliary features for cold items.

- <a id="year-p-40ed31860c0c"></a>(TOIS 2025) **[Cold-start User Recommendation via Heterogeneous Domain Adaptation](https://doi.org/10.1145/3746637)**. [Auxiliary Feature Alignment](#category-d-feature_align).
  Heterogeneous domain adaptation matches user-feature and interaction distributions in a shared space.

- <a id="year-p-46e2fa1f342a"></a>(KDD 2025) **[A Scalable and Efficient Signal Integration System for Job Matching](https://doi.org/10.1145/3711896.3737185)**. [arXiv](https://arxiv.org/abs/2507.09797). [External Relation Supplement](#category-l-relations).
  Language and graph representations mitigate cold-start job matching at industrial scale.

- <a id="year-p-e77b74a9ab7c"></a>(KDD 2025) **[Generating Long Semantic IDs in Parallel for Recommendation](https://doi.org/10.1145/3711896.3736979)**. [arXiv](https://arxiv.org/abs/2506.05781). [Code](https://github.com/facebookresearch/RPG_KDD2025). [Semantic Identifiers and Generative Recommendation](#category-l-semantic). **Related context**.
  Parallel long semantic IDs improve expressiveness and inference; related generative mechanism.

- <a id="year-p-04dbd49b0793"></a>(arXiv 2025) **[SaviorRec: Semantic-Behavior Alignment for Cold-Start Recommendation](https://arxiv.org/abs/2508.01375)**. [Knowledge Alignment](#category-c-align).
  Residual-quantized IDs maintain semantic-behavior alignment for cold-item CTR.

- <a id="year-p-e535af938efc"></a>(TORS 2025) **[Solving the Contextual Pure Cold-Start Problem under Uncertainty](https://doi.org/10.1145/3729245)**. [Cold Exploration](#category-c-explore).
  An uncertainty-based stochastic ranker addresses anonymous pure-cold media users and fair exposure.

- <a id="year-p-fe8323df4ba2"></a>(arXiv 2025) **[Short-Form Video Recommendations with Multimodal Embeddings: Addressing Cold-Start and Bias Challenges](https://arxiv.org/abs/2507.19346)**. [Feature Similarity Measurement](#category-c-sim).
  Fine-tuned vision-language retrieval supports a newly launched short-video service.

- <a id="year-p-e1992816c294"></a>(KDD 2025) **[Exploring Preference-Guided Diffusion Model for Cross-Domain Recommendation](https://doi.org/10.1145/3690624.3709220)**. [arXiv](https://arxiv.org/abs/2501.11671). [Embedding Mapping](#category-d-mapping).
  Preference-guided diffusion transfers source histories to cold target-domain users.

- <a id="year-p-c97f1e0f5036"></a>(KDD 2025) **[Online Item Cold-Start Recommendation with Popularity-Aware Meta-Learning](https://doi.org/10.1145/3690624.3709336)**. [arXiv](https://arxiv.org/abs/2411.11225). [Meta-Task Utilization](#category-c-meta_task).
  Popularity-defined tasks reweight content and behavior features for online cold items.

- <a id="year-p-cae265bbf42e"></a>(SIGIR 2025) **[AlphaFuse: Learn ID Embeddings for Sequential Recommendation in Null Space of Language Embeddings](https://doi.org/10.1145/3726302.3729894)**. [arXiv](https://arxiv.org/abs/2504.19218). [Code](https://github.com/Hugo-Chinn/AlphaFuse). [Modality-Enhanced Representation](#category-l-modality).
  Language-guided null-space learning preserves semantics and improves cold-user evaluation.

- <a id="year-p-f252ee2e464e"></a>(SIGIR 2025) **[Generative Recommender with End-to-End Learnable Item Tokenization](https://doi.org/10.1145/3726302.3729989)**. [arXiv](https://arxiv.org/abs/2409.05546). [Semantic Identifiers and Generative Recommendation](#category-l-semantic). **Related context**.
  End-to-end tokenization aligns item codes and generative recommendation; methodological background, not a strict cold-start claim.

- <a id="year-p-d50ff2a36b38"></a>(TOIS 2025) **[TCKT: Tree-Based Cross-domain Knowledge Transfer for Next POI Cold-Start Recommendation](https://doi.org/10.1145/3709137)**. [Learning Process](#category-d-process).
  Tree-based path generation and pretraining transfer third-party POI behavior across domains.

- <a id="year-p-5ec5b1c0b7db"></a>(arXiv 2025) **[Leveraging Multimodal Data and Side Users for Diffusion Cross-Domain Recommendation](https://arxiv.org/abs/2507.04000)**. [Domain-Enhanced Representation](#category-l-domain).
  LLM multimodal profiles condition diffusion transfer to cold target-domain users.

- <a id="year-p-4f9455fc76a0"></a>(arXiv 2025) **[Next-User Retrieval: Enhancing Cold-Start Recommendations via Generative Next-User Modeling](https://arxiv.org/abs/2506.15267)**. [Cold Exploration](#category-c-explore).
  Generative next-user retrieval expands the audience of newly introduced items; transformer use alone is not LLM evidence.

- <a id="year-p-54cf089cc440"></a>(arXiv 2025) **[GLoSS: Generative Language Models with Semantic Search for Sequential Recommendation](https://arxiv.org/abs/2506.01910)**. [Code](https://github.com/krishnacharya/GLoSS). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  LoRA-tuned language generation and semantic retrieval are evaluated on sparse user segments.

- <a id="year-p-fd29a7c3673d"></a>(TSMC: Systems 2025) **[Sharpness-Aware Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1109/tsmc.2025.3549400)**. [arXiv](https://arxiv.org/abs/2408.01931). [Embedding Mapping](#category-d-mapping).
  Sharpness-aware optimization improves mapping from source histories to cold target users.

- <a id="year-p-c8ee960a2bdb"></a>(arXiv 2025) **[Adaptive Candidate Retrieval with Dynamic Knowledge Graph Construction for Cold-Start Recommendation](https://arxiv.org/abs/2505.20773)**. [External Relation Supplement](#category-l-relations).
  Dynamic metadata-derived knowledge graphs support LLM multi-hop cold-item retrieval.

- <a id="year-p-674b6b058990"></a>(ICDE 2025) **[Personalized Multi-Interest Modeling for Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1109/icde65448.2025.00305)**. [arXiv](https://arxiv.org/abs/2604.25732). [Embedding Mapping](#category-d-mapping).
  Neural processes and normalizing flows transfer multiple user interests to a cold target domain.

- <a id="year-p-0ddb938d1ce5"></a>(arXiv 2025) **[Item Level Exploration Traffic Allocation in Large-scale Recommendation Systems](https://arxiv.org/abs/2505.09033)**. [Cold Exploration](#category-c-explore).
  Learned discoverability allocates exploration impressions to fresh items.

- <a id="year-p-850aef20117d"></a>(WWW Companion 2025) **[Personalized Diffusion Model Reshapes Cold-Start Bundle Recommendation](https://doi.org/10.1145/3701716.3735081)**. [arXiv](https://arxiv.org/abs/2505.14901). [Code](https://github.com/bt-nghia/DisCo). [Generative Completion and Uncertainty](#category-c-generate).
  Personalized diffusion generates representations for cold bundles.

- <a id="year-p-74a64fe8ffc4"></a>(arXiv 2025) **[HyPerAlign: Interpretable Personalized LLM Alignment via Hypothesis Generation](https://arxiv.org/abs/2505.00038)**. [Profiles and Memory Transfer](#category-p-memory). **Personalization extension**.
  Hypotheses inferred from a few writing examples enable sample-efficient personalization.

- <a id="year-p-2d578f008a5c"></a>(WWW 2025) **[Personalized Federated Recommendation for Cold-Start Users via Adaptive Knowledge Fusion](https://doi.org/10.1145/3696410.3714635)**. [Fusing Representation](#category-d-fuse).
  Transfers user prototypes and aligned item knowledge from warm federated clients to new clients.

- <a id="year-p-ebcee5ab04ea"></a>(arXiv 2025) **[LoRe: Personalizing LLMs via Low-Rank Reward Modeling](https://arxiv.org/abs/2504.14439)**. [Few-Shot Model and Reward Adaptation](#category-p-adapt). **Personalization extension**.
  Low-rank reward functions provide few-shot adaptation to unseen users.

- <a id="year-p-83d2939d9ed3"></a>(AAAI 2025) **[Addressing Cold-start Problem in Click-Through Rate Prediction via Supervised Diffusion Modeling](https://doi.org/10.1609/aaai.v39i12.33469)**. [arXiv](https://arxiv.org/abs/2504.06270). [Generative Completion and Uncertainty](#category-c-generate).
  Supervised diffusion maps side features to warmed-up cold-item embeddings.

- <a id="year-p-b946899d49fe"></a>(AAAI 2025) **[Feature-Structure Adaptive Completion Graph Neural Network for Cold-start Recommendation](https://doi.org/10.1609/aaai.v39i11.33309)**. [External Relation Supplement](#category-l-relations).
  LLM-assisted feature completion and three-channel graph completion address missing cold-node features and edges.

- <a id="year-p-17846c1677d4"></a>(AAAI 2025) **[Domain-Level Disentanglement Framework Based on Information Enhancement for Cross-Domain Cold-Start Recommendation](https://doi.org/10.1609/aaai.v39i12.33361)**. [Disentangled Representation](#category-d-disentangle).
  Domain-level disentanglement and personalized adaptation reduce transfer bias for completely new users.

- <a id="year-p-755378cf7bd4"></a>(AAAI 2025) **[DisCo: Graph-Based Disentangled Contrastive Learning for Cold-Start Cross-Domain Recommendation](https://doi.org/10.1609/aaai.v39i11.33312)**. [arXiv](https://arxiv.org/abs/2412.15005). [Code](https://github.com/HourunLi/2025-AAAI-DisCo). [Disentangled Representation](#category-d-disentangle).
  Intent-wise graph disentanglement and contrastive transfer reduce irrelevant source information.

- <a id="year-p-208cdb15231b"></a>(AAAI 2025) **[Counterfactual Task-augmented Meta-learning for Cold-start Sequential Recommendation](https://doi.org/10.1609/aaai.v39i12.33396)**. [Sequential Meta-Learning](#category-c-meta_seq).
  Counterfactual sequence tasks reduce the preference gap between regular and cold users.

- <a id="year-p-8de36078e374"></a>(arXiv 2025) **[Shallow AutoEncoding Recommender with Cold Start Handling via Side Features](https://arxiv.org/abs/2504.02288)**. [Robust Co-Training](#category-c-robust).
  Shallow autoencoding integrates side features for cold users and items.

- <a id="year-p-007289dc58fa"></a>(TKDE 2025) **[Making Non-Overlapping Matters: An Unsupervised Alignment Enhanced Cross-Domain Cold-Start Recommendation](https://doi.org/10.1109/tkde.2024.3511602)**. [Collaborative Filtering Alignment](#category-d-cf_align).
  Prototype mixtures and unsupervised preference-distribution alignment exploit non-overlapping users.

- <a id="year-p-c67ff71a880f"></a>(TKDE 2025) **[Dual Enhanced Meta-Learning With Adaptive Task Scheduler for Cold-Start Recommendation](https://doi.org/10.1109/tkde.2025.3529525)**. [Meta-Task Utilization](#category-c-meta_task).
  Warm-space embedding augmentation and adaptive task scheduling improve cold-start meta-learning.

- <a id="year-p-d45baf7ff848"></a>(arXiv 2025) **[HyperMAN: Hypergraph-enhanced Meta-learning Adaptive Network for Next POI Recommendation](https://arxiv.org/abs/2503.22049)**. [Heterogeneous Graph Relation](#category-g-hetero).
  Heterogeneous temporal, spatial, and preference hypergraphs combine with adaptive meta-learning for cold POIs.

- <a id="year-p-f52ca8b9360a"></a>(TORS 2025) **[Cold-Start Recommendation based on Knowledge Graph and Meta-Learning under Positive and Negative sampling](https://doi.org/10.1145/3654804)**. [Code](https://gitee.com/kyle-liao/crkm). [Knowledge Graph Relation](#category-g-kg).
  Knowledge-graph positive/negative sampling and meta-learning support cold users and items.

- <a id="year-p-a13bb465e974"></a>(WSDM 2025) **[Large Language Model Simulator for Cold-Start Recommendation](https://doi.org/10.1145/3701551.3703546)**. [Code](https://github.com/ColdLLM-Team/ColdLLM-repo). [Behavior Simulation](#category-l-simulation).
  ColdLLM filters candidate users and simulates interactions to warm up cold-item recommendations.

- <a id="year-p-acee3d848dd9"></a>(arXiv 2025) **[FilterLLM: Text-To-Distribution LLM for Billion-Scale Cold-Start Recommendation](https://arxiv.org/abs/2502.16924)**. [Behavior Simulation](#category-l-simulation).
  A text-to-distribution LLM predicts user interaction distributions for new items at scale.

- <a id="year-p-a81d9c1981a6"></a>(arXiv 2025) **[Unified Semantic and ID Representation Learning for Deep Recommenders](https://arxiv.org/abs/2502.16474)**. [Knowledge Alignment](#category-c-align). **Related context**.
  Joint semantic and ID tokenization improves generalization; a related representation method, not automatically an LLM.

- <a id="year-p-60fc9aed912f"></a>(arXiv 2025) **[iAgent: LLM Agent as a Shield between User and Recommender Systems](https://arxiv.org/abs/2502.14662)**. [Agentic Recommendation and User Simulation](#category-l-agent). **Related context**.
  User-side agents protect user interests and support less-active users; not presented as a dedicated strict cold-start benchmark.

- <a id="year-p-7851715a9e75"></a>(arXiv 2025) **[Order-agnostic Identifier for Large Language Model-based Generative Recommendation](https://arxiv.org/abs/2502.10833)**. [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Order-agnostic set identifiers support LLM generative recommendation and explicit cold-item ranking.

- <a id="year-p-e9edde4a6db6"></a>(CIKM Workshop 2025) **[MARC: Multimodal and Multi-Task Agentic Retrieval-Augmented Generation for Cold-Start Recommender System](https://arxiv.org/abs/2511.08181)**. *Accepted, author-reported*. [Code](https://github.com/diddbwls/cocktail_rec_agentrag). [Agentic Recommendation and User Simulation](#category-l-agent).
  Graph-grounded multimodal agentic RAG supports cold-start cocktail queries.

- <a id="year-p-ccf5f6f9b35c"></a>(SIGIR-AP 2025) **[MARCO: A Cooperative Knowledge Transfer Framework for Personalized Cross-domain Recommendations](https://arxiv.org/abs/2510.04508)**. *Accepted, author-reported*. [Code](https://github.com/xiewilliams/MARCO). [Learning Process](#category-d-process).
  Cooperative reinforcement learning controls multi-source cross-domain transfer.

- <a id="year-p-07ef72a68eed"></a>(EMNLP Workshop 2025) **[Enhancing Rating Prediction with Off-the-Shelf LLMs Using In-Context User Reviews](https://arxiv.org/abs/2510.00449)**. *Accepted, author-reported*. [Code](https://github.com/ynklab/rating-prediction-with-reviews). [Prompting LLMs for Recommendation](#category-l-prompt).
  In-context user reviews support rating prediction with limited personal data.

- <a id="year-p-39df5cdcf8bf"></a>(TORS 2025) **[Single-Branch Network Architectures to Close the Modality Gap in Multimodal Recommendation](https://arxiv.org/abs/2509.18807)**. *Accepted, author-reported*. [Code](https://github.com/hcai-mms/single-branch-networks). [Knowledge Alignment](#category-c-align).
  Shared branches and contrastive loss close content/collaborative gaps when modalities are missing.

- <a id="year-p-ad7fd652e4e4"></a>(RecSys Workshop 2025) **[Revealing Potential Biases in LLM-Based Recommender Systems in the Cold Start Setting](https://arxiv.org/abs/2508.20401)**. *Accepted, author-reported*. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Audits demographic and language biases under zero-context recommendation.

- <a id="year-p-54a8c27e598c"></a>(RecSys Workshop 2025) **[DenseRec: Revisiting Dense Content Embeddings for Sequential Transformer-based Recommendation](https://arxiv.org/abs/2508.18442)**. *Accepted, author-reported*. [Knowledge Alignment](#category-c-align).
  Learns a dual-path projection from dense content to item representations for unseen items.

- <a id="year-p-a6e33448d2f0"></a>(RecSys 2025) **[SocRipple: A Two-Stage Framework for Cold-Start Video Recommendations](https://arxiv.org/abs/2508.07241)**. *Accepted, author-reported*. [Homophily Network Relation](#category-g-homo).
  Creator social connections bootstrap exposure, followed by neighbor-based expansion.

- <a id="year-p-5d8bccd20a75"></a>(CIKM 2025) **[Efficient Multimodal Streaming Recommendation via Expandable Side Mixture-of-Experts](https://arxiv.org/abs/2508.05993)**. *Accepted, author-reported*. [Code](https://github.com/qykcq/Efficient-Multimodal-Streaming-Recommendation-via-Expandable-Side-Mixture-of-Experts). [Robust Co-Training](#category-c-robust).
  Expandable side experts adapt frozen multimodal encoders to new items and preference drift.

- <a id="year-p-4c71b3d9c076"></a>(COLM 2025) **[CUPID: Evaluating Personalized and Contextualized Alignment of LLMs from Interactions](https://arxiv.org/abs/2508.01674)**. *Accepted, author-reported*. [Personalization Benchmarks](#category-p-benchmark). **Related context**. **Personalization extension**.
  Context-dependent preference inference from interaction histories; contextual transfer rather than strict cold-start evaluation.

- <a id="year-p-9688c2cfadf3"></a>(RecSys 2025) **[Not Just What, But When: Integrating Irregular Intervals to LLM for Sequential Recommendation](https://arxiv.org/abs/2507.23209)**. [Code](https://github.com/sony/ds-research-code/tree/master/recsys25-IntervalLLM). [Efficient Tuning LLMs for Recommendation](#category-l-tune).
  Time-interval attention enhances LLM sequential recommendation and defines an interval-cold evaluation.

- <a id="year-p-98b6cc031928"></a>(RecSys 2025) **[Privacy Risks of LLM-Empowered Recommender Systems: An Inversion Attack Perspective](https://arxiv.org/abs/2508.03703)**. *Accepted, author-reported*. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval). **Related context**.
  Privacy audit of LLM recommenders; a deployment concern, not a cold-start method.

- <a id="year-p-60f30cbf07ce"></a>(RecSys 2025) **[Revisiting Prompt Engineering: A Comprehensive Evaluation for LLM-based Personalized Recommendation](https://arxiv.org/abs/2507.13525)**. *Accepted, author-reported*. [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).
  Single-user training-free recommendation compares prompts, accuracy, and inference cost.

- <a id="year-p-5a630c496e1d"></a>(EMNLP 2025) **[RecGPT: A Foundation Model for Sequential Recommendation](https://doi.org/10.18653/v1/2025.emnlp-main.513)**. [arXiv](https://arxiv.org/abs/2506.06270). [Semantic Identifiers and Generative Recommendation](#category-l-semantic).
  Text-derived semantic tokens support zero-shot sequential recommendation across domains.

- <a id="year-p-2d2f3f943fcb"></a>(NeurIPS 2025) **[AgentRecBench: Benchmarking LLM Agent-based Personalized Recommender Systems](https://doi.org/10.52202/085713-5156)**. [arXiv](https://arxiv.org/abs/2505.19623). [Agentic Recommendation and User Simulation](#category-l-agent).
  Agent simulator and benchmark include an explicit cold-start recommendation scenario.

- <a id="year-p-f47426757259"></a>(NeurIPS 2025) **[Teaching Language Models to Evolve with Users: Dynamic Profile Modeling for Personalized Alignment](https://arxiv.org/abs/2505.15456)**. *Accepted, author-reported*. [Preference Elicitation and Interactive Adaptation](#category-p-elicit). **Personalization extension**.
  Reinforcement learning refines user profiles interactively to address initial cold start.

- <a id="year-p-bdcafdd1dbc8"></a>(SIGIR 2025) **[DIFF: Dual Side-Information Filtering and Fusion for Sequential Recommendation](https://arxiv.org/abs/2505.13974)**. *Accepted, author-reported*. [Robust Co-Training](#category-c-robust). **Related context**.
  Frequency filtering and side-information fusion address sparse sequential recommendation; strict unseen-entity evaluation is not assumed.

- <a id="year-p-9a0bb97efdfc"></a>(LoG 2025) **[Tuning-Free LLM Can Build A Strong Recommender Under Sparse Connectivity And Knowledge Gap Via Extracting Intent](https://arxiv.org/abs/2505.10900)**. *Accepted, author-reported*. [External Relation Supplement](#category-l-relations).
  Offline LLM intent extraction adds graph connections for cold and long-tail entities.

- <a id="year-p-d2589eabde6e"></a>(EASE 2025) **[Bake Two Cakes with One Oven: RL for Defusing Popularity Bias and Cold-start in Third-Party Library Recommendations](https://arxiv.org/abs/2504.13772)**. *Accepted, author-reported*. [Information Aggregator Augmentation](#category-g-aggregator).
  Graph aggregation models cold projects and libraries, with reinforcement learning for exposure bias.

- <a id="year-p-3844f2ca44df"></a>(ACL Demo 2025) **[Scholar Inbox: Personalized Paper Recommendations for Scientists](https://doi.org/10.18653/v1/2025.acl-demo.30)**. [arXiv](https://arxiv.org/abs/2504.08385). [Cold Exploration](#category-c-explore).
  A science map and active rating queries initialize paper recommendations for new users.

- <a id="year-p-d65be3707523"></a>(AAAI 2025) **[Behavior Importance-Aware Graph Neural Architecture Search for Cross-Domain Recommendation](https://arxiv.org/abs/2504.07102)**. *Accepted, author-reported*. [Learning Process](#category-d-process). **Related context**.
  Architecture search and source-behavior weighting improve cross-domain transfer under sparse interactions.

- <a id="year-p-d672a1775351"></a>(EMNLP Industry 2025) **[LLMInit: A Free Lunch from Large Language Models for Selective Initialization of Recommendation](https://arxiv.org/abs/2503.01814)**. *Accepted, author-reported*. [Code](https://github.com/DavidZWZ/LLMInit). [Modality-Enhanced Representation](#category-l-modality).
  Selective initialization distills pretrained language embeddings into lightweight recommendation models.

- <a id="year-p-e6aa0c0eb028"></a>(TMLR 2025) **[Solving the Cold Start Problem on One's Own as an End User via Preference Transfer](https://arxiv.org/abs/2502.12398)**. *Accepted, author-reported*. [Learning Process](#category-d-process).
  End users transfer preferences across services without provider-side changes.

- <a id="year-p-1307a883abdf"></a>(TOIS 2025) **[User Behavior Simulation with Large Language Model-based Agents](https://doi.org/10.1145/3708985)**. [arXiv](https://arxiv.org/abs/2306.02552). [Agentic Recommendation and User Simulation](#category-l-agent). **Related context**.
  RecAgent simulates users and social interactions; related evaluation infrastructure rather than a demonstrated strict cold-start model.

- <a id="year-p-f3c1dfef6812"></a>(COLING 2025) **[Taxonomy-Guided Zero-Shot Recommendations with LLMs](https://arxiv.org/pdf/2406.14043)**. [arXiv](https://arxiv.org/abs/2406.14043). [Code](https://github.com/yueqingliang1/TaxRec). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-285bf0a9be3c"></a>(ECIR 2025) **[LLM is Knowledge Graph Reasoner: LLM’s Intuition-aware Knowledge Graph Reasoning for Cold-start Sequential Recommendation](https://doi.org/10.1007/978-3-031-88711-6_17)**. [arXiv](https://arxiv.org/abs/2412.12464). [External Relation Supplement](#category-l-relations).

- <a id="year-p-5902234a75a3"></a>(WWW 2025) **[Keyword-driven Retrieval-Augmented Large Language Models for Cold-start User Recommendations](https://arxiv.org/pdf/2405.19612)**. [arXiv](https://arxiv.org/abs/2405.19612). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-a737163a9f26"></a>(COLING 2025) **[Integrating Group-based Preferences from Coarse to Fine for Cold-start Users Recommendation](https://aclanthology.org/2025.coling-main.153.pdf)**. [Code](https://github.com/sygogo/GRAPECDR). [Embedding Mapping](#category-d-mapping).

- <a id="year-p-961f3cccbce5"></a>(SIGIR 2025) **[Comprehending Knowledge Graphs with Large Language Models for Recommender Systems](https://arxiv.org/pdf/2410.12229)**. [arXiv](https://arxiv.org/abs/2410.12229). [External Relation Supplement](#category-l-relations).

<a id="year-2024"></a>
### 2024

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-53d2e08a6f62"></a>(arXiv 2024) **[XRec: Large Language Models for Explainable Recommendation](https://arxiv.org/pdf/2406.02377)**. [arXiv](https://arxiv.org/abs/2406.02377). [Code](https://github.com/HKUDS/XRec). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-6f6e2fbcbecf"></a>(CAI 2024) **[Where to Move Next: Zero-shot Generalization of LLMs for Next POI Recommendation](https://ieeexplore.ieee.org/document/10605522)**. [Code](https://github.com/LLMMove/LLMMove). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-462e33166b83"></a>(KDD 2024) **[Warming Up Cold-Start CTR Prediction by Learning Item-Specific Feature Interactions](https://arxiv.org/pdf/2407.10112)**. [arXiv](https://arxiv.org/abs/2407.10112). [Attributed Graph Relation](#category-g-attr).

- <a id="year-p-2f2397762c1d"></a>(SDM 2024) **[Vietoris-Rips Complex: A New Direction for Cross-Domain Cold-Start Recommendation](https://doi.org/10.1137/1.9781611978032.87)**. [Code](https://github.com/ajaykv1/VRCDR). [Embedding Mapping](#category-d-mapping).

- <a id="year-p-bf34930ccf65"></a>(WWW 2024) **[User Distribution Mapping Modelling with Collaborative Filtering for Cross Domain Recommendation](https://doi.org/10.1145/3589334.3645331)**. [Collaborative Filtering Alignment](#category-d-cf_align).

- <a id="year-p-f724ca2dc19d"></a>(ACL 2024) **[Text-like Encoding of Collaborative Information in Large Language Models for Recommendation](https://aclanthology.org/2024.acl-long.497.pdf)**. [Code](https://github.com/zyang1580/BinLLM). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-c45baad73cc5"></a>(AAAI 2024) **[Temporally and Distributionally Robust Optimization for Cold-start Recommendation](https://arxiv.org/pdf/2312.09901.pdf)**. [arXiv](https://arxiv.org/abs/2312.09901). [Code](https://github.com/Linxyhaha/TDRO). [Robust Co-Training](#category-c-robust).

- <a id="year-p-b944a29788b9"></a>(RecSys 2024) **[Scene-wise Adaptive Network for Dynamic Cold-start Scenes Optimization in CTR Prediction](https://arxiv.org/pdf/2408.07278)**. [arXiv](https://arxiv.org/abs/2408.07278). [Code](https://github.com/ChrisLiiiii/SwAN). [Learning Process](#category-d-process).

- <a id="year-p-f93d6dbcedcd"></a>(arXiv 2024) **[Rec-GPT4V: Multimodal Recommendation with Large Vision-Language Models](https://arxiv.org/pdf/2402.08670)**. [arXiv](https://arxiv.org/abs/2402.08670). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-c743cf31cbde"></a>(SIGIR Workshop 2024) **[RAGSys: Item-Cold-Start Recommender as RAG System](https://doi.org/10.1145/3626772.3657984)**. [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-f8bf6e4cad04"></a>(arXiv 2024) **[Prompting Large Language Models for Recommender Systems: A Comprehensive Framework and Empirical Analysis](https://arxiv.org/pdf/2401.04997)**. [arXiv](https://arxiv.org/abs/2401.04997). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-cc35d1bbcc4b"></a>(RecSys 2024) **[Prompt Tuning for Item Cold-start Recommendation](https://doi.org/10.1145/3640457.3688126)**. [Code](https://github.com/PROMOREC/PROMO). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-eb05ef76dad6"></a>(AAAI 2024) **[Preference Aware Dual Contrastive Learning for Item Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/28763)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-6db1f8582172"></a>(SIGIR 2024) **[On Generative Agents in Recommendation](https://doi.org/10.1145/3626772.3657844)**. [arXiv](https://arxiv.org/abs/2310.10108). [Code](https://github.com/LehengTHU/Agent4Rec). [Agentic Recommendation and User Simulation](#category-l-agent). **Related context**.
  Agent4Rec studies fidelity of simulated users initialized from real histories; not itself a strict cold-start recommendation solution.

- <a id="year-p-a1466fc588f4"></a>(WWW 2024) **[NoteLLM: A Retrievable Large Language Model for Note Recommendation](https://doi.org/10.1145/3589335.3648314)**. [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-ac46dd4e18f7"></a>(arXiv 2024) **[NoteLLM-2: Multimodal Large Representation Models for Recommendation](https://arxiv.org/pdf/2405.16789)**. [arXiv](https://arxiv.org/abs/2405.16789). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-53d5b5799343"></a>(ICASSP 2024) **[Mutual Information Assisted Graph Convolution Network for Cold-Start Recommendation](https://ieeexplore.ieee.org/abstract/document/10447656)**. [Supplementary Graph Relation](#category-g-supp).

- <a id="year-p-edd13516bc1c"></a>(CIKM 2024) **[Mitigating Extreme Cold Start in Graph-based RecSys through Re-ranking](https://doi.org/10.1145/3627673.3680069)**. [Homophily Network Relation](#category-g-homo).

- <a id="year-p-1b6919c9395c"></a>(Neurocomputing 2024) **[Meta-learning on Dynamic Node Clustering Knowledge Graph for Cold-start Recommendation](https://www.sciencedirect.com/science/article/pii/S0925231224009639)**. [Knowledge Graph Relation](#category-g-kg).

- <a id="year-p-208d586f72a4"></a>(RecSys 2024) **[MARec: Metadata Alignment for cold-start Recommendation](https://doi.org/10.1145/3640457.3688125)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-4ec7f6db0018"></a>(arXiv 2024) **[Leveraging LLM Reasoning Enhances Personalized Recommender Systems](https://arxiv.org/pdf/2408.00802)**. [arXiv](https://arxiv.org/abs/2408.00802). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-55ae50b056fb"></a>(KDD 2024) **[Large Language Models meet Collaborative Filtering: An Efficient All-round LLM-based Recommender System](https://doi.org/10.1145/3637528.3671931)**. [Code](https://github.com/ghdtjr/A-LLMRec). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-b3d506adf14e"></a>(SIGIR 2024) **[Large Language Models for Next Point-of-Interest Recommendation](https://doi.org/10.1145/3626772.3657840)**. [Code](https://github.com/neolifer/LLM4POI). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-af6a8e7ba5ad"></a>(WWW 2024) **[Large Language Models as Data Augmenters for Cold-Start Item Recommendation](https://doi.org/10.1145/3589335.3651532)**. [External Relation Supplement](#category-l-relations).

- <a id="year-p-f8f69b0d6a93"></a>(arXiv 2024) **[Large Language Models as Conversational Movie Recommenders: A User Study](https://arxiv.org/pdf/2404.19093)**. [arXiv](https://arxiv.org/abs/2404.19093). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-7c810dd9ef8c"></a>(ECIR 2024) **[Large Language Models are Zero-Shot Rankers for Recommender Systems](https://arxiv.org/pdf/2305.08845)**. [arXiv](https://arxiv.org/abs/2305.08845). [Code](https://github.com/RUCAIBox/LLMRank). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-ff9b8c2a9476"></a>(SIGIR 2024) **[IDGenRec: LLM-RecSys Alignment with Textual ID Learning](https://doi.org/10.1145/3626772.3657821)**. [Code](https://github.com/agiresearch/IDGenRec). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-bf5225cba5f0"></a>(KBS 2024) **[Heterogeneous graph contrastive learning for cold start cross-domain recommendation](https://www.sciencedirect.com/science/article/pii/S0950705124006889)**. [Collaborative Filtering Alignment](#category-d-cf_align).

- <a id="year-p-9cadb1d63a7b"></a>(JIIS 2024) **[Graph Attention Networks with Adaptive Neighbor Graph Aggregation for Cold-Start Recommendation](https://doi.org/10.1007/s10844-024-00888-3)**. [Information Aggregator Augmentation](#category-g-aggregator).

- <a id="year-p-4b7604c8aef4"></a>(arXiv 2024) **[General Item Representation Learning for Cold-start Content Recommendations](https://arxiv.org/pdf/2404.13808)**. [arXiv](https://arxiv.org/abs/2404.13808). [Modality-Enhanced Representation](#category-l-modality).

- <a id="year-p-196ae41a19c8"></a>(NeurIPS 2024) **[Fine Tuning Out-of-Vocabulary Item Recommendation with User Sequence Imagination](https://openreview.net/forum?id=JyWAFGCJPl&noteId=ZNXCeXIT2V)**. [Code](https://github.com/Ruochen1003/USIM). [Supplementary Graph Relation](#category-g-supp).

- <a id="year-p-bf01b9789d1a"></a>(arXiv 2024) **[Exploring User Retrieval Integration towards Large Language Models for Cross-Domain Sequential Recommendation](https://arxiv.org/pdf/2406.03085)**. [arXiv](https://arxiv.org/abs/2406.03085). [Code](https://github.com/TingJShen/URLLM). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-5241cb19ff6a"></a>(WWW 2024) **[Enhancing Sequential Recommendation via LLM-based Semantic Embedding Learning](https://doi.org/10.1145/3589335.3648307)**. [Modality-Enhanced Representation](#category-l-modality).

- <a id="year-p-25a0347c876f"></a>(arXiv 2024) **[EasyRec: Simple yet Effective Language Models for Recommendation](https://arxiv.org/pdf/2408.08821)**. [arXiv](https://arxiv.org/abs/2408.08821). [Modality-Enhanced Representation](#category-l-modality).

- <a id="year-p-7c70d1aeb6dc"></a>(TMM 2024) **[Domain-Oriented Knowledge Transfer for Cross-Domain Recommendation](https://ieeexplore.ieee.org/abstract/document/10509785/)**. [Heterogeneous Connection](#category-d-connection).

- <a id="year-p-c99012960f71"></a>(WSDM 2024) **[Diff-MSR: A Diffusion Model Enhanced Paradigm for Cold-Start Multi-Scenario Recommendation](https://doi.org/10.1145/3616855.3635807)**. [Code](https://github.com/Applied-Machine-Learning-Lab/Diff-MSR). [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-e6ae5c0e8b7b"></a>(WWW 2024) **[Could Small Language Models Serve as Recommenders? Towards Data-centric Cold-start Recommendation](https://doi.org/10.1145/3589334.3645671)**. [Code](https://github.com/JacksonWuxs/PromptRec). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-ff311ac9299d"></a>(SIGIR 2024) **[Content-based Graph Reconstruction for Cold-start Item Recommendation](https://doi.org/10.1145/3626772.3657801)**. [Supplementary Graph Relation](#category-g-supp).

- <a id="year-p-e6aebf10797c"></a>(DASFAA 2024) **[Common Sense Enhanced Knowledge-based Recommendation with Large Language Model](https://arxiv.org/pdf/2403.18325)**. [arXiv](https://arxiv.org/abs/2403.18325). [External Relation Supplement](#category-l-relations).

- <a id="year-p-0e2f9f13b521"></a>(PAKDD 2024) **[Collaborative Filtering in Latent Space: A Bayesian Approach for Cold-Start Music Recommendation](https://doi.org/10.1007/978-981-97-2262-4_9)**. [Robust Co-Training](#category-c-robust).

- <a id="year-p-acec1dfa05b8"></a>(arXiv 2024) **[CoRAL: Collaborative Retrieval-Augmented Large Language Models Improve Long-tail Recommendation](https://arxiv.org/pdf/2403.06447)**. [arXiv](https://arxiv.org/abs/2403.06447). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-c159265de43c"></a>(SIGIR 2024) **[CMCLRec: Cross-modal Contrastive Learning for User Cold-start Sequential Recommendation](https://doi.org/10.1145/3626772.3657839)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-b9ca5b02afd2"></a>(WSDM 2024) **[CDRNP: Cross-Domain Recommendation to Cold-Start Users via Neural Process](https://arxiv.org/pdf/2401.12732.pdf)**. [arXiv](https://arxiv.org/abs/2401.12732). [Learning Process](#category-d-process).

- <a id="year-p-e17332bffca5"></a>(KDD 2024) **[Bridging Items and Language: A Transition Paradigm for Large Language Model-Based Recommendation](https://doi.org/10.1145/3637528.3671884)**. [Code](https://github.com/Linxyhaha/TransRec). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-1bac64c43062"></a>(RecSys 2024) **[A Multi-modal Modeling Framework for Cold-start Short-video Recommendation](https://doi.org/10.1145/3640457.3688098)**. [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-dac3cc0835b0"></a>(TKDD 2024) **[A Dual Perspective Framework of Knowledge-correlation for Cross-domain Recommendation](https://doi.org/10.1145/3652520)**. [Fusing Representation](#category-d-fuse).

<a id="year-2023"></a>
### 2023

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-0ce3ebfa698b"></a>(arXiv 2023) **[Zero-Shot Next-Item Recommendation using Large Pretrained Language Models](https://arxiv.org/pdf/2304.03153)**. [arXiv](https://arxiv.org/abs/2304.03153). [Code](https://github.com/AGI-Edgerunners/LLM-Next-Item-Rec). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-3330bede719c"></a>(TORS 2023) **[User Cold-start Problem in Multi-armed Bandits: When the First Recommendations Guide the User’s Experience](https://doi.org/10.1145/3554819)**. [Cold Exploration](#category-c-explore).

- <a id="year-p-260aa0dad214"></a>(TOIS 2023) **[User Cold-Start Recommendation via Inductive Heterogeneous Graph Neural Network](https://doi.org/10.1145/3560487)**. [Heterogeneous Graph Relation](#category-g-hetero).

- <a id="year-p-f5612b4211bb"></a>(RecSys 2023) **[Uncovering ChatGPT’s Capabilities in Recommender Systems](https://doi.org/10.1145/3604915.3610646)**. [Code](https://github.com/rainym00d/LLM4RS). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-e1bedf12708d"></a>(SIGIR 2023) **[Uncertainty-aware Consistency Learning for Cold-Start Item Recommendation](https://doi.org/10.1145/3539618.3592078)**. [Supplementary Graph Relation](#category-g-supp).

- <a id="year-p-95320fa296c9"></a>(WSDM 2023) **[Towards Universal Cross-Domain Recommendation](https://doi.org/10.1145/3539597.3570366)**. [Code](https://github.com/cjx96/UniCDR). [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-f3ab5dc32137"></a>(CIKM 2023) **[Task-Difficulty-Aware Meta-Learning with Adaptive Update Strategies for User Cold-Start Recommendation](https://doi.org/10.1145/3583780.3615074)**. [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-f77a6a4b4fc2"></a>(RecSys 2023) **[TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation](https://doi.org/10.1145/3604915.3608857)**. [Code](https://github.com/SAI990323/TALLRec). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-a07e7fb7fc59"></a>(CIKM 2023) **[Self-supervised Contrastive Enhancement with Symmetric Few-shot Learning Towers for Cold-start News Recommendation](https://doi.org/10.1145/3583780.3615053)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-13d1cc7b5282"></a>(RecSys 2023) **[Retrieval-augmented Recommender System: Enhancing Recommender Systems with Large Language Models](https://doi.org/10.1145/3604915.3608889)**. [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-c2b120a043e3"></a>(RecSys 2023) **[Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5)](https://doi.org/10.1145/3523227.3546767)**. [Code](https://github.com/jeykigung/P5). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-293c15b26537"></a>(AAAI 2023) **[REMIT: Reinforced Multi-Interest Transfer for Cross-Domain Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/26181/25953)**. [Code](https://github.com/mufusu21/REMIT). [Heterogeneous Connection](#category-d-connection).

- <a id="year-p-e63bb741b443"></a>(CIKM 2023) **[Prompt Distillation for Efficient LLM-based Recommendation](https://lileipisces.github.io/files/CIKM23-POD-paper.pdf)**. [Code](https://github.com/lileipisces/POD). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-972f101a6f9c"></a>(arXiv 2023) **[One Model for All: Large Language Models are Domain-Agnostic Recommendation Systems](https://arxiv.org/pdf/2310.14304)**. [arXiv](https://arxiv.org/abs/2310.14304). [Modality-Enhanced Representation](#category-l-modality).

- <a id="year-p-8c3b6f930e71"></a>(RecSys 2023) **[Multi-task Item-attribute Graph Pre-training for Strict Cold-start Item Recommendation](https://doi.org/10.1145/3604915.3608806)**. [Code](https://github.com/YuweiCao-UIC/ColdGPT). [Attributed Graph Relation](#category-g-attr).

- <a id="year-p-7462d12d2fd6"></a>(CIKM 2023) **[Modeling Preference as Weighted Distribution over Functions for User Cold-start Recommendation](https://doi.org/10.1145/3583780.3614972)**. [Code](https://github.com/xuan92ta/WDoF). [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-cac450758f1b"></a>(CIKM 2023) **[Meta-Learning with Adaptive Weighted Loss for Imbalanced Cold-Start Recommendation](https://arxiv.org/pdf/2302.14640.pdf)**. [arXiv](https://arxiv.org/abs/2302.14640). [Code](https://github.com/YangYongJin/MELO). [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-c92ba2a81611"></a>(WSDM 2023) **[Meta Policy Learning for Cold-Start Conversational Recommendation](https://doi.org/10.1145/3539597.3570443)**. [Code](https://github.com/zdchu/MetaCRS). [Cold Exploration](#category-c-explore).

- <a id="year-p-ea259ebf7705"></a>(SIGIR 2023) **[M2EU: Meta Learning for Cold-start Recommendation via Enhancing User Preference Estimation](https://doi.org/10.1145/3539618.3591719)**. [Code](https://github.com/zhenchaowu/M2EU). [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-05c86cec14f4"></a>(arXiv 2023) **[Leveraging Large Language Models for Pre-trained Recommender Systems](https://arxiv.org/pdf/2308.10837)**. [arXiv](https://arxiv.org/abs/2308.10837). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-505a891bf8bb"></a>(CIKM 2023) **[Large Language Models as Zero-Shot Conversational Recommenders](https://doi.org/10.1145/3583780.3614949)**. [Code](https://github.com/AaronHeee/LLMs-as-Zero-Shot-Conversational-RecSys). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-de7e402515ae"></a>(RecSys 2023) **[Large Language Models are Competitive Near Cold-start Recommenders for Language- and Item-based Preferences](https://doi.org/10.1145/3604915.3608845)**. [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-b1f3d02bab3a"></a>(RecSys 2023) **[Large Language Model Augmented Narrative Driven Recommendations](https://doi.org/10.1145/3604915.3608829)**. [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-b4418fe1d0fd"></a>(EMNLP 2023) **[LLM4Vis: Explainable Visualization Recommendation using ChatGPT](https://aclanthology.org/2023.emnlp-industry.64.pdf)**. [Code](https://github.com/demoleiwang/LLM4Vis). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-999c81dc7fa4"></a>(CIKM Workshop 2023) **[Is ChatGPT a Good Recommender? A Preliminary Study](https://arxiv.org/pdf/2304.10149)**. [arXiv](https://arxiv.org/abs/2304.10149). [Code](https://github.com/williamliujl/LLMRec). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-b591b181d3a4"></a>(MM 2023) **[GoRec: A Generative Cold-Start Recommendation Framework](https://le-wu.com/files/Publications/CONFERENCES/MM23-GoRec-bai.pdf)**. [Code](https://github.com/HaoyueBai98/GoRec). [Robust Co-Training](#category-c-robust).

- <a id="year-p-a6782aa160f9"></a>(BigData 2023) **[Dual-Teacher Knowledge Distillation for Strict Cold-Start Recommendation](https://ieeexplore.ieee.org/abstract/document/10386104/)**. [Code](https://github.com/DavidZWZ/DTKD_SCS). [Knowledge Alignment](#category-c-align).

- <a id="year-p-51eb9df6b3de"></a>(WWW 2023) **[Cross-domain recommendation via user interest alignment](https://doi.org/10.1145/3543507.3583263)**. [Code](https://github.com/Data-Designer/COAST). [Collaborative Filtering Alignment](#category-d-cf_align).

- <a id="year-p-35672dd5585b"></a>(IJCNN 2023) **[Cross-Modal Content Inference and Feature Enrichment for Cold-Start Recommendation](https://arxiv.org/pdf/2307.02761.pdf)**. [arXiv](https://arxiv.org/abs/2307.02761). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-66f3c241cd1d"></a>(TKDE 2023) **[Contrastive Proxy Kernel Stein Path Alignment for Cross-Domain Cold-Start Recommendation](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10005854)**. [Auxiliary Feature Alignment](#category-d-feature_align).

- <a id="year-p-ba41fa896072"></a>(TOIS 2023) **[Contrastive Multi-view Interest Learning for Cross-domain Sequential Recommendation](https://doi.org/10.1145/3632402)**. [Code](https://github.com/ZSHKJWBY/CMVCDR). [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-b8802416961b"></a>(TOIS 2023) **[Contrastive Graph Prompt-tuning for Cross-domain Recommendation](https://doi.org/10.1145/3618298)**. [Learning Process](#category-d-process).

- <a id="year-p-d3e480485a6c"></a>(WWW 2023) **[Contrastive Collaborative Filtering for Cold-Start Item Recommendation](https://doi.org/10.1145/3543507.3583286)**. [Code](https://github.com/zzhin/CCFCRec). [Knowledge Alignment](#category-c-align).

- <a id="year-p-d625d2147824"></a>(WWW 2023) **[ColdNAS: Search to Modulate for User Cold-Start Recommendation](https://doi.org/10.1145/3543507.3583344)**. [Code](https://github.com/LARS-research/ColdNAS). [Cold Exploration](#category-c-explore).

- <a id="year-p-0d64e201d030"></a>(DASFAA 2023) **[Cold & Warm Net: Addressing Cold-Start Users in Recommender Systems](https://arxiv.org/pdf/2309.15646)**. [arXiv](https://arxiv.org/abs/2309.15646). [Knowledge Alignment](#category-c-align).

- <a id="year-p-48a71477f19a"></a>(arXiv 2023) **[CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation](https://arxiv.org/pdf/2310.19488)**. [arXiv](https://arxiv.org/abs/2310.19488). [Code](https://github.com/zyang1580/CoLLM). [Efficient Tuning LLMs for Recommendation](#category-l-tune).

- <a id="year-p-5ec7fa772e30"></a>(CIKM 2023) **[Boosting Meta-Learning Cold-Start Recommendation with Graph Neural Network](https://doi.org/10.1145/3583780.3615283)**. [Aggregation Scope Expansion](#category-g-scope).

- <a id="year-p-a962583e2828"></a>(ICDE 2023) **[Automatic Fusion Network for Cold-start CVR Prediction with Explicit Multi-Level Representation](https://ieeexplore.ieee.org/document/10184698)**. [Code](https://github.com/Scarlett2333/autofuse). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-b325d16240be"></a>(CIKM 2023) **[An Unified Search and Recommendation Foundation Model for Cold-Start Scenario](https://arxiv.org/pdf/2309.08939.pdf)**. [arXiv](https://arxiv.org/abs/2309.08939). [Modality-Enhanced Representation](#category-l-modality).

- <a id="year-p-5fa070eeb7e5"></a>(SIGIR 2023) **[Aligning Distillation For Cold-start Item Recommendation](https://doi.org/10.1145/3539618.3591732)**. [Code](https://github.com/zfnWong/ALDI). [Knowledge Alignment](#category-c-align).

- <a id="year-p-f3b9f47283a6"></a>(SIGIR 2023) **[A Preference Learning Decoupling Framework for User Cold-Start Recommendation](https://doi.org/10.1145/3539618.3591627)**. [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-32558a9d13f4"></a>(TOIS 2023) **[A Multi-strategy-based Pre-training Method for Cold-start Recommendation](https://doi.org/10.1145/3544107)**. [Information Aggregator Augmentation](#category-g-aggregator).

<a id="year-2022"></a>
### 2022

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-e61988e27c99"></a>(SIGIR 2022) **[Socially-aware Dual Contrastive Learning for Cold-Start Recommendation](https://doi.org/10.1145/3477495.3531780)**. [Homophily Network Relation](#category-g-homo).

- <a id="year-p-4468a344baf6"></a>(ECIR 2022) **[Zero-Shot Recommendation as Language Modeling](https://arxiv.org/pdf/2112.04184)**. [arXiv](https://arxiv.org/abs/2112.04184). [Code](https://github.com/sileod/language-model-recommendation). [Prompting LLMs for Recommendation](#category-l-prompt).

- <a id="year-p-a89ab16d28de"></a>(SIGIR 2022) **[Transform Cold-Start Users into Warm via Fused Behaviors in Large-Scale Recommendation](https://doi.org/10.1145/3477495.3531797)**. [Robust Co-Training](#category-c-robust).

- <a id="year-p-12086ff6a73f"></a>(KDD 2022) **[Task-optimized User Clustering based on Mobile App Usage for Cold-start Recommendations](https://www.cs.ucdavis.edu/~hchen/paper/liu2022dauc.pdf)**. [Collaborative Filtering Alignment](#category-d-cf_align).

- <a id="year-p-2576a272ee64"></a>(CIKM 2022) **[Task Similarity Aware Meta Learning for Cold-Start Recommendation](https://doi.org/10.1145/3511808.3557709)**. [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-57574a1f250e"></a>(AAAI 2022) **[SMINet: State-Aware Multi-Aspect Interests Representation Network for Cold-Start Users Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/20824/20583)**. [Code](https://github.com/wanjietao/Fliggy-SMINet-AAAI2022). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-1a4500b21a68"></a>(CIKM 2022) **[Revisiting Cold-Start Problem in CTR Prediction: Augmenting Embedding via GAN](https://doi.org/10.1145/3511808.3557684)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-0110d0222b98"></a>(WSDM 2022) **[Personalized Transfer of User Preferences for Cross-domain Recommendation](https://doi.org/10.1145/3488560.3498392)**. [Code](https://github.com/easezyc/WSDM2022-PTUPCDR). [Embedding Mapping](#category-d-mapping).

- <a id="year-p-0b7c9c0ea83c"></a>(WWW 2022) **[PNMTA: A Pretrained Network Modulation and Task Adaptation Approach for User Cold-Start Recommendation](https://doi.org/10.1145/3485447.3511963)**. [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-92b33d7ba59e"></a>(CIKM 2022) **[Multimodal Meta-Learning for Cold-Start Sequential Recommendation](https://doi.org/10.1145/3511808.3557101)**. [Code](https://github.com/Cleanspeech317/Multimodal-Meta-Learning-for-Cold-Start-Sequential-Recommendation). [Sequential Meta-Learning](#category-c-meta_seq).

- <a id="year-p-50b472798417"></a>(TKDE 2022) **[MetaKG: Meta-Learning on Knowledge Graph for Cold-Start Recommendation](https://arxiv.org/pdf/2202.03851)**. [arXiv](https://arxiv.org/abs/2202.03851). [Code](https://github.com/ZJU-DAILY/MetaKG). [Knowledge Graph Relation](#category-g-kg).

- <a id="year-p-1dda1b703e6d"></a>(SIGIR 2022) **[Improving Item Cold-start Recommendation via Model-agnostic Conditional Variational Autoencoder](https://arxiv.org/pdf/2205.13795.pdf)**. [arXiv](https://arxiv.org/abs/2205.13795). [Code](https://github.com/BestActionNow/CVAR). [Robust Co-Training](#category-c-robust).

- <a id="year-p-7366303e957f"></a>(CIKM 2022) **[Generative Adversarial Zero-Shot Learning for Cold-Start News Recommendation](https://doi.org/10.1145/3511808.3557335)**. [Knowledge Alignment](#category-c-align).

- <a id="year-p-d66aeb22fda1"></a>(SIGIR 2022) **[Generative Adversarial Framework for Cold-Start Item Recommendation](https://doi.org/10.1145/3477495.3531897)**. [Code](https://github.com/zfnWong/GAR). [Knowledge Alignment](#category-c-align).

- <a id="year-p-f6dc9289a08e"></a>(CIKM 2022) **[GIFT: Graph-guIded Feature Transfer for Cold-Start Video Click-Through Rate Prediction](https://arxiv.org/pdf/2202.11525.pdf)**. [arXiv](https://arxiv.org/abs/2202.11525). [Heterogeneous Graph Relation](#category-g-hetero).

- <a id="year-p-65a2bff17dfd"></a>(CIKM 2022) **[FedCDR: Federated Cross-Domain Recommendation for Privacy-Preserving Rating Prediction](https://doi.org/10.1145/3511808.3557320)**. [Embedding Mapping](#category-d-mapping).

- <a id="year-p-bd63ad3d058d"></a>(CIKM 2022) **[Cross-domain Recommendation via Adversarial Adaptation](https://doi.org/10.1145/3511808.3557277)**. [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-b83755f45beb"></a>(ICDE 2022) **[Cross-Domain Recommendation to Cold-Start Users via Variational Information Bottleneck](https://arxiv.org/pdf/2203.16863.pdf)**. [arXiv](https://arxiv.org/abs/2203.16863). [Code](https://github.com/cjx96/CDRIB). [Fusing Representation](#category-d-fuse).

- <a id="year-p-bef33154b167"></a>(TKDE 2022) **[Cross-Domain Meta-Learner for Cold-Start Recommendation](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9904902)**. [Learning Process](#category-d-process).

- <a id="year-p-f7148f2c9318"></a>(ICDE 2022) **[Contrastive Learning for Sequential Recommendation](https://arxiv.org/pdf/2010.14395)**. [arXiv](https://arxiv.org/abs/2010.14395). [Auxiliary Feature Alignment](#category-d-feature_align).

- <a id="year-p-a2b9a124d97f"></a>(Neurocomputing 2022) **[Binary Multi-Modal Matrix Factorization for Fast Item Cold-Start Recommendation](https://www.sciencedirect.com/science/article/pii/S0925231222009870)**. [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-a49aa3b485fd"></a>(WWW 2022) **[Alleviating Cold-start Problem in CTR Prediction with A Variational Embedding Learning Framework](https://arxiv.org/pdf/2201.10980.pdf)**. [arXiv](https://arxiv.org/abs/2201.10980). [Robust Co-Training](#category-c-robust).

- <a id="year-p-520f1582b083"></a>(CIKM 2022) **[Addressing Cold Start in Product Search via Empirical Bayes](https://doi.org/10.1145/3511808.3557066)**. [Cold Exploration](#category-c-explore).

- <a id="year-p-fb09d0be79c6"></a>(AAAI 2022) **[A Dynamic Meta-Learning Model for Time-Sensitive Cold-Start Recommendations](https://ojs.aaai.org/index.php/AAAI/article/view/20756/20515)**. [Code](https://github.com/ritmininglab/A-Dynamic-Meta-Learning-Model-for-Time-Sensitive-Cold-Start-Recommendations). [Sequential Meta-Learning](#category-c-meta_seq).

<a id="year-2021"></a>
### 2021

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-5defcc3ea39a"></a>(SIGIR 2021) **[Learning Graph Meta Embeddings for Cold-Start Ads in Click-Through Rate Prediction](https://doi.org/10.1145/3404835.3462879)**. [arXiv](https://arxiv.org/abs/2105.08909). [Code](https://github.com/oywtece/gme). [Homophily Network Relation](#category-g-homo).

- <a id="year-p-0368b2ed4a35"></a>(CIKM 2021) **[Zero Shot on the Cold-Start Problem: Model-Agnostic Interest Learning for Recommender Systems](https://arxiv.org/pdf/2108.13592.pdf)**. [arXiv](https://arxiv.org/abs/2108.13592). [Code](https://github.com/LiangjunFeng/MAIL). [Robust Co-Training](#category-c-robust).

- <a id="year-p-9aad3570b177"></a>(TKDE 2021) **[User-specific Adaptive Fine-tuning for Cross-domain Recommendations](https://arxiv.org/pdf/2106.07864)**. [arXiv](https://arxiv.org/abs/2106.07864). [Learning Process](#category-d-process).

- <a id="year-p-8a3807e01bdd"></a>(SIGIR 2021) **[Transfer-Meta Framework for Cross-domain Recommendation to Cold-Start Users](https://arxiv.org/pdf/2105.04785.pdf)**. [arXiv](https://arxiv.org/abs/2105.04785). [Learning Process](#category-d-process).

- <a id="year-p-30f4fc7209f7"></a>(WWW 2021) **[Task-adaptive Neural Process for User Cold-Start Recommendation](https://doi.org/10.1145/3442381.3449908)**. [Code](https://github.com/IIEdm/TaNP). [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-335fb4746b01"></a>(SIGIR 2021) **[Sequential Recommendation for Cold-start Users with Meta Transitional Learning](https://arxiv.org/pdf/2107.06427.pdf)**. [arXiv](https://arxiv.org/abs/2107.06427). [Code](https://github.com/wangjlgz/MetaTL). [Sequential Meta-Learning](#category-c-meta_seq).

- <a id="year-p-6895b7766d6b"></a>(CIKM 2021) **[Reinforcement Learning to Optimize Lifetime Value in Cold-Start Recommendation](https://arxiv.org/pdf/2108.09141.pdf)**. [arXiv](https://arxiv.org/abs/2108.09141). [Cold Exploration](#category-c-explore).

- <a id="year-p-3acb9694b1d5"></a>(SIGIR 2021) **[Privileged Graph Distillation for Cold Start Recommendation](https://arxiv.org/pdf/2105.14975.pdf)**. [arXiv](https://arxiv.org/abs/2105.14975). [Heterogeneous Graph Relation](#category-g-hetero).

- <a id="year-p-77d667d6af4b"></a>(IJCAI 2021) **[Preference-Adaptive Meta-Learning for Cold-Start Recommendation](https://www.ijcai.org/proceedings/2021/0222.pdf)**. [Code](https://github.com/ustcbeuli/PAML). [Homophily Network Relation](#category-g-homo).

- <a id="year-p-1255bb997137"></a>(WSDM 2021) **[Pre-Training Graph Neural Networks for Cold-Start Users and Items Representation](https://doi.org/10.1145/3437963.3441738)**. [Aggregation Scope Expansion](#category-g-scope).

- <a id="year-p-e6df257babfc"></a>(AAAI 2021) **[Personalized Adaptive Meta Learning for Cold-start User Preference Prediction](https://ojs.aaai.org/index.php/AAAI/article/view/17287/17094)**. [Meta-Task Utilization](#category-c-meta_task).

- <a id="year-p-ea130cbe9a08"></a>(KDD 2021) **[Multi-view Denoising Graph Auto-Encoders on Heterogeneous Information Networks for Cold-start Recommendation](https://doi.org/10.1145/3447548.3467427)**. [Code](https://github.com/qianlima-lab/MvDGAE). [Heterogeneous Graph Relation](#category-g-hetero).

- <a id="year-p-ae51845392fc"></a>(TKDE 2021) **[Multi-modal Discrete Collaborative Filtering for Efficient Cold-start Recommendation](https://www.zzmylq.com/data/tkde2021.pdf)**. [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-8670c36ed1aa"></a>(CIKM 2021) **[Low-dimensional Alignment for Cross-Domain Recommendation](https://doi.org/10.1145/3459637.3482137)**. [Collaborative Filtering Alignment](#category-d-cf_align).

- <a id="year-p-bf9326fdec23"></a>(NeurIPS 2021) **[Leveraging Distribution Alignment via Stein Path for Cross-Domain Cold-Start Recommendation](https://proceedings.neurips.cc/paper/2021/file/a0443c8c8c3372d662e9173c18faaa2c-Paper.pdf)**. [Auxiliary Feature Alignment](#category-d-feature_align).

- <a id="year-p-75c957fe8f4f"></a>(SIGIR 2021) **[Learning to Warm Up Cold Item Embeddings for Cold-start Recommendation with Meta Scaling and Shifting Networks](https://doi.org/10.1145/3404835.3462843)**. [Meta-Embedding Initialization](#category-c-meta_init).

- <a id="year-p-4cdfbd58926e"></a>(SIGIR 2021) **[Fairness among New Items in Cold Start Recommender Systems](https://doi.org/10.1145/3404835.3462948)**. [Code](https://github.com/Zziwei/Fairness-in-Cold-Start-Recommendation). [Benchmarks, Diagnostics, Datasets, and Deployment Audits](#category-e-eval).

- <a id="year-p-7450cb86d974"></a>(SIGIR 2021) **[FORM: Follow the Online Regularized Meta-Leader for Cold-Start Recommendation](https://doi.org/10.1145/3404835.3462831)**. [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-6c25d526a24f"></a>(MM 2021) **[Contrastive Learning for Cold-Start Recommendation](https://doi.org/10.1145/3474085.3475665)**. [Code](https://github.com/weiyinwei/CLCRec). [Knowledge Alignment](#category-c-align).

- <a id="year-p-b8e50556bea5"></a>(AAAI 2021) **[Cold-start Sequential Recommendation via Meta Learner](https://ojs.aaai.org/index.php/AAAI/article/view/16601/16408)**. [Sequential Meta-Learning](#category-c-meta_seq).

- <a id="year-p-82b387751a16"></a>(SIGIR 2021) **[Cluster-Based Bandits: Fast Cold-Start for Recommender System New Users](https://doi.org/10.1145/3404835.3463033)**. [Homophily Network Relation](#category-g-homo).

- <a id="year-p-1968b23d9d96"></a>(CIKM 2021) **[CMML: Contextual Modulation Meta Learning for Cold-Start Recommendation](https://arxiv.org/pdf/2108.10511.pdf)**. [arXiv](https://arxiv.org/abs/2108.10511). [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-6abeb02c18ca"></a>(WSDM 2021) **[Alleviating Cold-Start Problems in Recommendation through Pseudo-Labelling over Knowledge Graph](https://doi.org/10.1145/3437963.3441773)**. [Knowledge Graph Relation](#category-g-kg).

- <a id="year-p-138b6f379bfd"></a>(KDD 2021) **[A Semi-Personalized System for User Cold Start Recommendation on Music Streaming Apps](https://arxiv.org/pdf/2106.03819.pdf)**. [arXiv](https://arxiv.org/abs/2106.03819). [Code](https://github.com/deezer/semi_perso_user_cold_start). [Feature Similarity Measurement](#category-c-sim).

<a id="year-2020"></a>
### 2020

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-25fe79722f20"></a>(CIKM 2020) **[Zero-Shot Heterogeneous Transfer Learning from Recommender Systems to Cold-Start Search Retrieval](https://doi.org/10.1145/3340531.3412752)**. [Fusing Representation](#category-d-fuse).

- <a id="year-p-f0e832b74a7a"></a>(SIGIR 2020) **[Recommendation for New Users and New Items via Randomized Training and Mixture-of-Experts Transformation](https://doi.org/10.1145/3397271.3401178)**. [Code](https://github.com/Zziwei/Heater--Cold-Start-Recommendation). [Robust Co-Training](#category-c-robust).

- <a id="year-p-a67d24189392"></a>(AAAI 2020) **[Multi-Feature Discrete Collaborative Filtering for Fast Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/5360/5216)**. [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-4fbeaef88df8"></a>(KDD 2020) **[Meta-learning on Heterogeneous Information Networks for Cold-start Recommendation](https://yuanfulu.github.io/publication/KDD-MetaHIN.pdf)**. [Code](https://github.com/rootlu/MetaHIN). [Heterogeneous Graph Relation](#category-g-hetero).

- <a id="year-p-f2e01903f27a"></a>(KDD 2020) **[MAMO: Memory-Augmented Meta-Optimization for Cold-start Recommendation](https://arxiv.org/pdf/2007.03183.pdf)**. [arXiv](https://arxiv.org/abs/2007.03183). [Code](https://github.com/dongmanqing/Code-for-MAMO). [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-35d58b849a6d"></a>(IJCAI 2020) **[Internal and Contextual Attention Network for Cold-start Multi-channel Matching in Recommendation](https://www.ijcai.org/proceedings/2020/0379.pdf)**. [Code](https://github.com/zhijieqiu/ICAN). [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-5890a4650265"></a>(MM 2020) **[How to Learn Item Representation for Cold-Start Multimedia Recommendation?](https://doi.org/10.1145/3394171.3413628)**. [Code](https://github.com/duxy-me/MTPR). [Robust Co-Training](#category-c-robust).

- <a id="year-p-6dc2e1886d8e"></a>(CIKM 2020) **[Dual Autoencoder Network with Swap Reconstruction for Cold-Start Recommendation](https://doi.org/10.1145/3340531.3412069)**. [Code](https://github.com/bbjy/DAN). [Fusing Representation](#category-d-fuse).

- <a id="year-p-c5122e80ca95"></a>(TKDE 2020) **[Deep Pairwise Hashing for Cold-start Recommendation](https://arxiv.org/pdf/2011.00944)**. [arXiv](https://arxiv.org/abs/2011.00944). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-45706d1c4a84"></a>(SIGIR 2020) **[DCDIR: A Deep Cross-Domain Recommendation System for Cold Start Users in Insurance Domain](https://arxiv.org/pdf/2007.13316.pdf)**. [arXiv](https://arxiv.org/abs/2007.13316). [Embedding Mapping](#category-d-mapping).

- <a id="year-p-57f144ff8317"></a>(SIGIR 2020) **[Content-aware Neural Hashing for Cold-start Recommendation](https://arxiv.org/pdf/2006.00617.pdf)**. [arXiv](https://arxiv.org/abs/2006.00617). [Code](https://github.com/casperhansen/NeuHash-CF). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-d0ec74c68e4e"></a>(SIGIR 2020) **[CATN: Cross-Domain Recommendation for Cold-Start Users via Aspect Transfer Network](https://arxiv.org/pdf/2005.10549.pdf)**. [arXiv](https://arxiv.org/abs/2005.10549). [Code](https://github.com/AkiraZC/CATN). [Fusing Representation](#category-d-fuse).

- <a id="year-p-8999e8e6b8f3"></a>(TKDE 2020) **[Attribute Graph Neural Networks for Strict Cold Start Recommendation](https://ieeexplore.ieee.org/abstract/document/9261110)**. [Attributed Graph Relation](#category-g-attr).

- <a id="year-p-a28d030e22a8"></a>(ICDM Workshop 2020) **[Attentive-Feature Transfer based on Mapping for Cross-domain Recommendation](https://ieeexplore.ieee.org/abstract/document/9346486)**. [Embedding Mapping](#category-d-mapping).

- <a id="year-p-decb33963c66"></a>(SIGIR 2020) **[A Heterogeneous Information Network based Cross Domain Insurance Recommendation System for Cold Start Users](https://doi.org/10.1145/3397271.3401426)**. [Embedding Mapping](#category-d-mapping).

- <a id="year-p-72fbf1d51910"></a>(SIGIR 2020) **[A Heterogeneous Graph Neural Model for Cold-start Recommendation](https://eprints.gla.ac.uk/215377/1/215377.pdf)**. [Heterogeneous Graph Relation](#category-g-hetero).

<a id="year-2019"></a>
### 2019

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-9c33bf045635"></a>(SIGIR 2019) **[Warm Up Cold-start Advertisements: Improving CTR Predictions via Learning to Learn ID Embeddings](https://doi.org/10.1145/3331184.3331268)**. [Code](https://github.com/Feiyang/MetaEmbedding). [Meta-Embedding Initialization](#category-c-meta_init).

- <a id="year-p-8d1ddc57d8a3"></a>(CIKM 2019) **[Semi-Supervised Learning for Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1145/3357384.3357914)**. [Embedding Mapping](#category-d-mapping).

- <a id="year-p-fdff39c1c97f"></a>(TNNLS 2019) **[RecSys-DAN: Discriminative Adversarial Networks for Cross-Domain Recommender Systems](https://arxiv.org/pdf/1903.10794)**. [arXiv](https://arxiv.org/abs/1903.10794). [Disentangled Representation](#category-d-disentangle).

- <a id="year-p-a7ba5ce575dc"></a>(WWW 2019) **[Preliminary Investigation of Alleviating User Cold-Start Problem in E-commerce with Deep Cross-Domain Recommender System](https://doi.org/10.1145/3308560.3316596)**. [Fusing Representation](#category-d-fuse).

- <a id="year-p-7a874b4f071c"></a>(IJCNN 2019) **[Meta-Learning for User Cold-Start Recommendation](https://ieeexplore.ieee.org/document/8852100)**. [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-289beff33f4d"></a>(KDD 2019) **[MeLU: Meta-Learned User Preference Estimator for Cold-Start Recommendation](https://arxiv.org/pdf/1908.00413.pdf)**. [arXiv](https://arxiv.org/abs/1908.00413). [Code](https://github.com/hoyeoplee/MeLU). [Meta-Learning Optimization](#category-c-meta_opt).

- <a id="year-p-e783baa42ce9"></a>(AAAI 2019) **[From Zero-Shot Learning to Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/download/4324/4202)**. [Code](https://github.com/lijin118/LLAE). [Robust Co-Training](#category-c-robust).

- <a id="year-p-342954cc61b0"></a>(AAAI 2019) **[Deeply Fusing Reviews and Contents for Cold Start Users in Cross-Domain Recommendation Systems](https://ojs.aaai.org/index.php/AAAI/article/view/3773/3651)**. [Fusing Representation](#category-d-fuse).

<a id="year-2018"></a>
### 2018

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-99414ce5b043"></a>(AAAI 2018) **[Transferable Contextual Bandit for Cross-Domain Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/11699/11558)**. [Code](https://github.com/HCDM/BanditLib). [Embedding Mapping](#category-d-mapping).

- <a id="year-p-8b9b0810766b"></a>(ICDM 2018) **[A General Cross-domain Recommendation Framework via Bayesian Neural Network](https://freshricardo.github.io/publications/ICDM.pdf)**. [Fusing Representation](#category-d-fuse).

- <a id="year-p-d7439411c67a"></a>(TIST 2018) **[A Cross-Domain Recommendation Mechanism for Cold-Start Users Based on Partial Least Squares Regression](https://doi.org/10.1145/3231601)**. [Learning Process](#category-d-process).

<a id="year-2017"></a>
### 2017

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-ba4d0b9fa63b"></a>(NeurIPS 2017) **[DropoutNet: Addressing Cold Start in Recommender Systems](https://proceedings.neurips.cc/paper_files/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf)**. [Code](https://github.com/layer6ai-labs/DropoutNet). [Robust Co-Training](#category-c-robust).

- <a id="year-p-f3c26fe8a893"></a>(IJCAI 2017) **[Cross-Domain Recommendation: An Embedding and Mapping Approach](https://static.aminer.cn/upload/pdf/program/59ae3c262bbe271c4c71f007_0.pdf)**. [Embedding Mapping](#category-d-mapping).

<a id="year-2016"></a>
### 2016

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-73509ce80121"></a>(BigData 2016) **[Solving Cold-Start Problem in Large-scale Recommendation Engines: A Deep Learning Approach](https://arxiv.org/pdf/1611.05480)**. [arXiv](https://arxiv.org/abs/1611.05480). [Feature Similarity Measurement](#category-c-sim).

- <a id="year-p-67a278a92424"></a>(TOIS 2016) **[Learning Informative Priors from Heterogeneous Domains to Improve Recommendation in Cold-Start User Domains](https://doi.org/10.1145/2976737)**. [Learning Process](#category-d-process).

<a id="year-2015"></a>
### 2015

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-e2c7f0d7e693"></a>(TKDE 2015) **[Social Recommendation with Cross-Domain Transferable Knowledge](https://pengcui.thumedialab.com/papers/TKDE-CrossDomain.pdf)**. [Heterogeneous Connection](#category-d-connection).

- <a id="year-p-82014f2a753d"></a>(TKDD 2015) **[Improving Top-N Recommendation for Cold-Start Users via Cross-Domain Information](https://doi.org/10.1145/2724720)**. [Heterogeneous Connection](#category-d-connection).

- <a id="year-p-dcf3a2dc3a97"></a>(WWW 2015) **[A Multi-View Deep Learning Approach for Cross Domain User Modeling in Recommendation Systems](https://doi.org/10.1145/2736277.2741667)**. [Fusing Representation](#category-d-fuse).

<a id="year-2013"></a>
### 2013

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-3739cb28a035"></a>(NeurIPS 2013) **[Deep Content-based Music Recommendation](https://proceedings.neurips.cc/paper/2013/file/b3ba8f1bee1238a2f37603d90b58898d-Paper.pdf)**. [Feature Similarity Measurement](#category-c-sim).

<a id="year-2011"></a>
### 2011

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-17bdc60a9d2f"></a>(KDD 2011) **[Collaborative Topic Modeling for Recommending Scientific Articles](https://doi.org/10.1145/2020408.2020480)**. [Feature Similarity Measurement](#category-c-sim).

<a id="year-2001"></a>
### 2001

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="year-p-deff778694d0"></a>(SIGIR 2001) **[Generative Models for Cold-Start Recommendations](https://www.andrewschein.com/publications/aispopung_rec.pdf)**. [Generative Completion and Uncertainty](#category-c-generate).

<a id="papers-by-category"></a>
## Papers by category

Each work has one primary category. Cross-cutting mechanisms are described in the entry and its [registry record](data/papers.json).

### Content Features

#### Data-Incomplete Learning

<a id="category-c-robust"></a>
##### 🚩 Robust Co-Training

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-cc2517313118"></a>(arXiv 2026) **[Beyond Covers and Titles: Evidence-First Ranking for Robust Cold-Start Recommendation](https://arxiv.org/abs/2611.26249)**. [Year view](#year-p-cc2517313118).
  Body evidence and bounded packaging residuals defend cold-video ranking against manipulative edits.

- <a id="category-p-6e4abb7c0e5b"></a>(KDD 2026) **[Denoising Implicit Feedback for Cold-start Recommendation](https://doi.org/10.1145/3770855.3818367)**. [arXiv](https://arxiv.org/abs/2606.19658). [Year view](#year-p-6e4abb7c0e5b).
  Denoises content-derived implicit feedback for cold-start items.

- <a id="category-p-506c04372515"></a>(RecSys Workshop 2026) **[SwapRec: Warming Up Cold Items Through Training-Time Swaps](https://arxiv.org/abs/2609.00913)**. *Accepted, author-reported*. [Year view](#year-p-506c04372515).
  Training-time content-neighbor swapping improves cold-item generalization.

- <a id="category-p-a5807e9577e0"></a>(AAAI 2026) **[MoToRec: Sparse-Regularized Multimodal Tokenization for Cold-Start Recommendation](https://arxiv.org/abs/2602.11062)**. [Code](https://github.com/Camilla-jl/MoToRec). [Year view](#year-p-a5807e9577e0).
  Multimodal tokenization and graph-enhanced robustness address missing interactions; semantic tokens alone do not make it an LLM method.

- <a id="category-p-03cda4eda7b9"></a>(arXiv 2025) **[Warmer for Less: A Cost-Efficient Strategy for Cold-Start Recommendations at Pinterest](https://arxiv.org/abs/2512.17277)**. [Year view](#year-p-03cda4eda7b9).
  Residual side features, score regularization, and mixup improve sparse fresh-content ranking at Pinterest.

- <a id="category-p-de1039b565c9"></a>(RecSys 2025) **[Let It Go? Not Quite: Addressing Item Cold Start in Sequential Recommendations with Content-Based Initialization](https://doi.org/10.1145/3705328.3748038)**. [arXiv](https://arxiv.org/abs/2507.19473). [Year view](#year-p-de1039b565c9).
  Small trainable deltas preserve content-based initialization for cold items.

- <a id="category-p-8de36078e374"></a>(arXiv 2025) **[Shallow AutoEncoding Recommender with Cold Start Handling via Side Features](https://arxiv.org/abs/2504.02288)**. [Year view](#year-p-8de36078e374).
  Shallow autoencoding integrates side features for cold users and items.

- <a id="category-p-5d8bccd20a75"></a>(CIKM 2025) **[Efficient Multimodal Streaming Recommendation via Expandable Side Mixture-of-Experts](https://arxiv.org/abs/2508.05993)**. *Accepted, author-reported*. [Code](https://github.com/qykcq/Efficient-Multimodal-Streaming-Recommendation-via-Expandable-Side-Mixture-of-Experts). [Year view](#year-p-5d8bccd20a75).
  Expandable side experts adapt frozen multimodal encoders to new items and preference drift.

- <a id="category-p-bdcafdd1dbc8"></a>(SIGIR 2025) **[DIFF: Dual Side-Information Filtering and Fusion for Sequential Recommendation](https://arxiv.org/abs/2505.13974)**. *Accepted, author-reported*. [Year view](#year-p-bdcafdd1dbc8). **Related context**.
  Frequency filtering and side-information fusion address sparse sequential recommendation; strict unseen-entity evaluation is not assumed.

- <a id="category-p-c45baad73cc5"></a>(AAAI 2024) **[Temporally and Distributionally Robust Optimization for Cold-start Recommendation](https://arxiv.org/pdf/2312.09901.pdf)**. [arXiv](https://arxiv.org/abs/2312.09901). [Code](https://github.com/Linxyhaha/TDRO). [Year view](#year-p-c45baad73cc5).

- <a id="category-p-0e2f9f13b521"></a>(PAKDD 2024) **[Collaborative Filtering in Latent Space: A Bayesian Approach for Cold-Start Music Recommendation](https://doi.org/10.1007/978-981-97-2262-4_9)**. [Year view](#year-p-0e2f9f13b521).

- <a id="category-p-b591b181d3a4"></a>(MM 2023) **[GoRec: A Generative Cold-Start Recommendation Framework](https://le-wu.com/files/Publications/CONFERENCES/MM23-GoRec-bai.pdf)**. [Code](https://github.com/HaoyueBai98/GoRec). [Year view](#year-p-b591b181d3a4).

- <a id="category-p-a89ab16d28de"></a>(SIGIR 2022) **[Transform Cold-Start Users into Warm via Fused Behaviors in Large-Scale Recommendation](https://doi.org/10.1145/3477495.3531797)**. [Year view](#year-p-a89ab16d28de).

- <a id="category-p-1dda1b703e6d"></a>(SIGIR 2022) **[Improving Item Cold-start Recommendation via Model-agnostic Conditional Variational Autoencoder](https://arxiv.org/pdf/2205.13795.pdf)**. [arXiv](https://arxiv.org/abs/2205.13795). [Code](https://github.com/BestActionNow/CVAR). [Year view](#year-p-1dda1b703e6d).

- <a id="category-p-a49aa3b485fd"></a>(WWW 2022) **[Alleviating Cold-start Problem in CTR Prediction with A Variational Embedding Learning Framework](https://arxiv.org/pdf/2201.10980.pdf)**. [arXiv](https://arxiv.org/abs/2201.10980). [Year view](#year-p-a49aa3b485fd).

- <a id="category-p-0368b2ed4a35"></a>(CIKM 2021) **[Zero Shot on the Cold-Start Problem: Model-Agnostic Interest Learning for Recommender Systems](https://arxiv.org/pdf/2108.13592.pdf)**. [arXiv](https://arxiv.org/abs/2108.13592). [Code](https://github.com/LiangjunFeng/MAIL). [Year view](#year-p-0368b2ed4a35).

- <a id="category-p-f0e832b74a7a"></a>(SIGIR 2020) **[Recommendation for New Users and New Items via Randomized Training and Mixture-of-Experts Transformation](https://doi.org/10.1145/3397271.3401178)**. [Code](https://github.com/Zziwei/Heater--Cold-Start-Recommendation). [Year view](#year-p-f0e832b74a7a).

- <a id="category-p-5890a4650265"></a>(MM 2020) **[How to Learn Item Representation for Cold-Start Multimedia Recommendation?](https://doi.org/10.1145/3394171.3413628)**. [Code](https://github.com/duxy-me/MTPR). [Year view](#year-p-5890a4650265).

- <a id="category-p-e783baa42ce9"></a>(AAAI 2019) **[From Zero-Shot Learning to Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/download/4324/4202)**. [Code](https://github.com/lijin118/LLAE). [Year view](#year-p-e783baa42ce9).

- <a id="category-p-ba4d0b9fa63b"></a>(NeurIPS 2017) **[DropoutNet: Addressing Cold Start in Recommender Systems](https://proceedings.neurips.cc/paper_files/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf)**. [Code](https://github.com/layer6ai-labs/DropoutNet). [Year view](#year-p-ba4d0b9fa63b).

<a id="category-c-align"></a>
##### 🚩 Knowledge Alignment

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-e5265d8a23cd"></a>(arXiv 2026) **[Bridging the Topological Divide: Dual-Branch Graph Distillation with Semantic Priors for Robust Cold-Start Recommendation](https://arxiv.org/abs/2610.19578)**. [Year view](#year-p-e5265d8a23cd).
  A semantic student distills graph-teacher representations and calibrates new-item embedding norms.

- <a id="category-p-e849b79f9f14"></a>(RecSys 2026) **[Learning Sparse Representations of Multimodal Content for Enhanced Cold Item Recommendation](https://doi.org/10.1145/3773078.3831760)**. [arXiv](https://arxiv.org/abs/2607.17184). [Year view](#year-p-e849b79f9f14).
  Learns sparse multimodal content representations for cold-item recommendation.

- <a id="category-p-a52e2d5f3bff"></a>(WWW 2026) **[COINS: SemantiC Ids Enhanced COLd Item RepresentatioN for Click-through Rate Prediction in E-commerce Search](https://doi.org/10.1145/3774904.3792902)**. [arXiv](https://arxiv.org/abs/2510.12604). [Year view](#year-p-a52e2d5f3bff).
  Residual and product quantization align semantic codes with collaborative signals for cold-item CTR; not necessarily an LLM.

- <a id="category-p-fca8b23b690c"></a>(arXiv 2026) **[PinCLIP: Large-scale Foundational Multimodal Representation at Pinterest](https://arxiv.org/abs/2603.03544)**. [Year view](#year-p-fca8b23b690c).
  Aligns vision-language representations with recommendation neighbors for fresh Pinterest content.

- <a id="category-p-04dbd49b0793"></a>(arXiv 2025) **[SaviorRec: Semantic-Behavior Alignment for Cold-Start Recommendation](https://arxiv.org/abs/2508.01375)**. [Year view](#year-p-04dbd49b0793).
  Residual-quantized IDs maintain semantic-behavior alignment for cold-item CTR.

- <a id="category-p-a81d9c1981a6"></a>(arXiv 2025) **[Unified Semantic and ID Representation Learning for Deep Recommenders](https://arxiv.org/abs/2502.16474)**. [Year view](#year-p-a81d9c1981a6). **Related context**.
  Joint semantic and ID tokenization improves generalization; a related representation method, not automatically an LLM.

- <a id="category-p-39df5cdcf8bf"></a>(TORS 2025) **[Single-Branch Network Architectures to Close the Modality Gap in Multimodal Recommendation](https://arxiv.org/abs/2509.18807)**. *Accepted, author-reported*. [Code](https://github.com/hcai-mms/single-branch-networks). [Year view](#year-p-39df5cdcf8bf).
  Shared branches and contrastive loss close content/collaborative gaps when modalities are missing.

- <a id="category-p-54a8c27e598c"></a>(RecSys Workshop 2025) **[DenseRec: Revisiting Dense Content Embeddings for Sequential Transformer-based Recommendation](https://arxiv.org/abs/2508.18442)**. *Accepted, author-reported*. [Year view](#year-p-54a8c27e598c).
  Learns a dual-path projection from dense content to item representations for unseen items.

- <a id="category-p-eb05ef76dad6"></a>(AAAI 2024) **[Preference Aware Dual Contrastive Learning for Item Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/28763)**. [Year view](#year-p-eb05ef76dad6).

- <a id="category-p-208d586f72a4"></a>(RecSys 2024) **[MARec: Metadata Alignment for cold-start Recommendation](https://doi.org/10.1145/3640457.3688125)**. [Year view](#year-p-208d586f72a4).

- <a id="category-p-c159265de43c"></a>(SIGIR 2024) **[CMCLRec: Cross-modal Contrastive Learning for User Cold-start Sequential Recommendation](https://doi.org/10.1145/3626772.3657839)**. [Year view](#year-p-c159265de43c).

- <a id="category-p-a07e7fb7fc59"></a>(CIKM 2023) **[Self-supervised Contrastive Enhancement with Symmetric Few-shot Learning Towers for Cold-start News Recommendation](https://doi.org/10.1145/3583780.3615053)**. [Year view](#year-p-a07e7fb7fc59).

- <a id="category-p-a6782aa160f9"></a>(BigData 2023) **[Dual-Teacher Knowledge Distillation for Strict Cold-Start Recommendation](https://ieeexplore.ieee.org/abstract/document/10386104/)**. [Code](https://github.com/DavidZWZ/DTKD_SCS). [Year view](#year-p-a6782aa160f9).

- <a id="category-p-d3e480485a6c"></a>(WWW 2023) **[Contrastive Collaborative Filtering for Cold-Start Item Recommendation](https://doi.org/10.1145/3543507.3583286)**. [Code](https://github.com/zzhin/CCFCRec). [Year view](#year-p-d3e480485a6c).

- <a id="category-p-0d64e201d030"></a>(DASFAA 2023) **[Cold & Warm Net: Addressing Cold-Start Users in Recommender Systems](https://arxiv.org/pdf/2309.15646)**. [arXiv](https://arxiv.org/abs/2309.15646). [Year view](#year-p-0d64e201d030).

- <a id="category-p-5fa070eeb7e5"></a>(SIGIR 2023) **[Aligning Distillation For Cold-start Item Recommendation](https://doi.org/10.1145/3539618.3591732)**. [Code](https://github.com/zfnWong/ALDI). [Year view](#year-p-5fa070eeb7e5).

- <a id="category-p-1a4500b21a68"></a>(CIKM 2022) **[Revisiting Cold-Start Problem in CTR Prediction: Augmenting Embedding via GAN](https://doi.org/10.1145/3511808.3557684)**. [Year view](#year-p-1a4500b21a68).

- <a id="category-p-7366303e957f"></a>(CIKM 2022) **[Generative Adversarial Zero-Shot Learning for Cold-Start News Recommendation](https://doi.org/10.1145/3511808.3557335)**. [Year view](#year-p-7366303e957f).

- <a id="category-p-d66aeb22fda1"></a>(SIGIR 2022) **[Generative Adversarial Framework for Cold-Start Item Recommendation](https://doi.org/10.1145/3477495.3531897)**. [Code](https://github.com/zfnWong/GAR). [Year view](#year-p-d66aeb22fda1).

- <a id="category-p-6c25d526a24f"></a>(MM 2021) **[Contrastive Learning for Cold-Start Recommendation](https://doi.org/10.1145/3474085.3475665)**. [Code](https://github.com/weiyinwei/CLCRec). [Year view](#year-p-6c25d526a24f).

<a id="category-c-explore"></a>
##### 🚩 Cold Exploration

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-956e80a614e7"></a>(arXiv 2026) **[Challenges and Solutions for Bandits in the Wild: Warm-Started Mixture Bandits for Cross-Cohort Slate Recommendation](https://arxiv.org/abs/2609.37800)**. [Year view](#year-p-956e80a614e7).
  Transfers cohort priors into Thompson sampling for sparse new-user slate recommendation.

- <a id="category-p-43253eba5f84"></a>(arXiv 2026) **[Dynamic Prior Thompson Sampling for Cold-Start Exploration in Recommender Systems](https://arxiv.org/abs/2602.00943)**. [Year view](#year-p-43253eba5f84).
  Dynamic priors improve Thompson-sampling exploration of new items.

- <a id="category-p-70127b174e34"></a>(KDD 2026) **[PinEqualizer: Full Funnel Content Exploration and Debiasing System at Pinterest](https://arxiv.org/abs/2607.22518)**. *Accepted, author-reported*. [Year view](#year-p-70127b174e34).
  Full-funnel exploration improves exposure of newly arriving content.

- <a id="category-p-2cec12df4891"></a>(arXiv 2025) **[Pairwise and Attribute-Aware Decision Tree-Based Preference Elicitation for Cold-Start Recommendation](https://arxiv.org/abs/2510.27342)**. [Year view](#year-p-2cec12df4891).
  Pairwise and attribute-aware questions elicit preferences from new users.

- <a id="category-p-10e14d243355"></a>(RecSys 2025) **[Item-centric Exploration for Cold Start Problem](https://doi.org/10.1145/3705328.3748113)**. [arXiv](https://arxiv.org/abs/2507.09423). [Year view](#year-p-10e14d243355).
  Bayesian item-centric controls find an audience for newly introduced content.

- <a id="category-p-e535af938efc"></a>(TORS 2025) **[Solving the Contextual Pure Cold-Start Problem under Uncertainty](https://doi.org/10.1145/3729245)**. [Year view](#year-p-e535af938efc).
  An uncertainty-based stochastic ranker addresses anonymous pure-cold media users and fair exposure.

- <a id="category-p-4f9455fc76a0"></a>(arXiv 2025) **[Next-User Retrieval: Enhancing Cold-Start Recommendations via Generative Next-User Modeling](https://arxiv.org/abs/2506.15267)**. [Year view](#year-p-4f9455fc76a0).
  Generative next-user retrieval expands the audience of newly introduced items; transformer use alone is not LLM evidence.

- <a id="category-p-0ddb938d1ce5"></a>(arXiv 2025) **[Item Level Exploration Traffic Allocation in Large-scale Recommendation Systems](https://arxiv.org/abs/2505.09033)**. [Year view](#year-p-0ddb938d1ce5).
  Learned discoverability allocates exploration impressions to fresh items.

- <a id="category-p-3844f2ca44df"></a>(ACL Demo 2025) **[Scholar Inbox: Personalized Paper Recommendations for Scientists](https://doi.org/10.18653/v1/2025.acl-demo.30)**. [arXiv](https://arxiv.org/abs/2504.08385). [Year view](#year-p-3844f2ca44df).
  A science map and active rating queries initialize paper recommendations for new users.

- <a id="category-p-3330bede719c"></a>(TORS 2023) **[User Cold-start Problem in Multi-armed Bandits: When the First Recommendations Guide the User’s Experience](https://doi.org/10.1145/3554819)**. [Year view](#year-p-3330bede719c).

- <a id="category-p-c92ba2a81611"></a>(WSDM 2023) **[Meta Policy Learning for Cold-Start Conversational Recommendation](https://doi.org/10.1145/3539597.3570443)**. [Code](https://github.com/zdchu/MetaCRS). [Year view](#year-p-c92ba2a81611).

- <a id="category-p-d625d2147824"></a>(WWW 2023) **[ColdNAS: Search to Modulate for User Cold-Start Recommendation](https://doi.org/10.1145/3543507.3583344)**. [Code](https://github.com/LARS-research/ColdNAS). [Year view](#year-p-d625d2147824).

- <a id="category-p-520f1582b083"></a>(CIKM 2022) **[Addressing Cold Start in Product Search via Empirical Bayes](https://doi.org/10.1145/3511808.3557066)**. [Year view](#year-p-520f1582b083).

- <a id="category-p-6895b7766d6b"></a>(CIKM 2021) **[Reinforcement Learning to Optimize Lifetime Value in Cold-Start Recommendation](https://arxiv.org/pdf/2108.09141.pdf)**. [arXiv](https://arxiv.org/abs/2108.09141). [Year view](#year-p-6895b7766d6b).

<a id="category-c-sim"></a>
##### 🚩 Feature Similarity Measurement

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-1482127ef61f"></a>(arXiv 2026) **[Personalized and Multi-View Representation for Federated Cold-Start Recommendation](https://arxiv.org/abs/2608.27826)**. [Year view](#year-p-1482127ef61f).
  Attribute-driven multi-view representations for federated cold-item recommendation.

- <a id="category-p-f32d7352577d"></a>(arXiv 2026) **[Multimedia Asset Personalization via Multimodal Embeddings at Netflix](https://arxiv.org/abs/2608.18322)**. [Year view](#year-p-f32d7352577d).
  Foundation-model multimedia features address new-title and asset cold start.

- <a id="category-p-7fa288e08607"></a>(arXiv 2026) **[EviRec: Continual Evidence Learning for Dual Cold-Start POI Recommendation](https://arxiv.org/abs/2609.20313)**. [Year view](#year-p-7fa288e08607).
  Candidate-specific reliability gates combine mobility, memory, and lifecycle evidence for new users and POIs.

- <a id="category-p-a4d145b0cabc"></a>(TORS 2026) **[Adopting State-of-the-Art Pretrained Audio Representations for Music Recommender Systems](https://doi.org/10.1145/3808222)**. [arXiv](https://arxiv.org/abs/2604.23077). [Year view](#year-p-a4d145b0cabc).
  Compares pretrained audio representations for warm and cold music recommendation.

- <a id="category-p-85689d102bc8"></a>(SIGIR 2026) **[Sparse Contrastive Learning for Content-Based Cold Item Recommendation](https://doi.org/10.1145/3805712.3809975)**. [arXiv](https://arxiv.org/abs/2604.12990). [Year view](#year-p-85689d102bc8).
  Purely content-based sparse contrastive similarity for cold items, without collaborative alignment.

- <a id="category-p-7bbc1dd5c20c"></a>(UMAP 2026) **[Leveraging Artist Catalogs for Cold-Start Music Recommendation](https://doi.org/10.1145/3774935.3806178)**. [arXiv](https://arxiv.org/abs/2604.07090). [Year view](#year-p-7bbc1dd5c20c).
  Artist-catalog information supports semi-cold music recommendation.

- <a id="category-p-393690c21243"></a>(arXiv 2026) **[Revisiting Content-Based Music Recommendation: Efficient Feature Aggregation from Large-Scale Music Models](https://arxiv.org/abs/2604.20847)**. [Code](https://github.com/zreach/TASTE). [Year view](#year-p-393690c21243). **Related context**.
  Framework aggregates audio features for music recommendation, including cold-item use.

- <a id="category-p-6e275d6d77fe"></a>(CIKM Workshop 2026) **[OptiCover: A Scalable and Multi-Surface Framework for Cold-Start Visual Optimization under Semantic Constraints](https://arxiv.org/abs/2611.12727)**. *Accepted, author-reported*. [Year view](#year-p-6e275d6d77fe).
  Frozen CLIP scoring and vision-language grounding for cold-start cover optimization.

- <a id="category-p-05483986190a"></a>(KDD Workshop 2026) **[Proximity Features: Privacy-Compliant Cold-Start Personalization at Airbnb](https://arxiv.org/abs/2607.12246)**. *Accepted, author-reported*. [Year view](#year-p-05483986190a).
  Geographic aggregate proximity features provide signals for new users.

- <a id="category-p-010ede691bbf"></a>(SIGIR 2026) **[Well Begun is Half Done: Training-Free and Model-Agnostic Semantically Guaranteed User Representation Initialization for Multimodal Recommendation](https://arxiv.org/abs/2604.14839)**. *Accepted, author-reported*. [Year view](#year-p-010ede691bbf).
  Semantic-guided initialization improves multimodal cold-start representations without a meta-learning claim.

- <a id="category-p-9eb1a328c010"></a>(KDD 2026) **[Hi-SAM: A Hierarchical Structure-Aware Multi-modal Framework for Large-Scale Recommendation](https://arxiv.org/abs/2602.11799)**. *Accepted, author-reported*. [Year view](#year-p-9eb1a328c010). **Related context**.
  Multimodal semantic tokenization improves sparse item representations; no LLM world-knowledge claim.

- <a id="category-p-11c793008dd8"></a>(CIKM 2025) **[Multi-modal Adaptive Mixture of Experts for Cold-start Recommendation](https://doi.org/10.1145/3746252.3760837)**. [arXiv](https://arxiv.org/abs/2508.08042). [Code](https://github.com/L2R-UET/MAMEX). [Year view](#year-p-11c793008dd8).
  A gating network weights modality-specific experts for cold items.

- <a id="category-p-57bbea766ccf"></a>(arXiv 2025) **[Maximum Impact with Fewer Features: Efficient Feature Selection for Cold-Start Recommenders through Collaborative Importance Weighting](https://arxiv.org/abs/2508.06455)**. [Year view](#year-p-57bbea766ccf).
  Collaborative importance selects a compact set of auxiliary features for cold items.

- <a id="category-p-fe8323df4ba2"></a>(arXiv 2025) **[Short-Form Video Recommendations with Multimodal Embeddings: Addressing Cold-Start and Bias Challenges](https://arxiv.org/abs/2507.19346)**. [Year view](#year-p-fe8323df4ba2).
  Fine-tuned vision-language retrieval supports a newly launched short-video service.

- <a id="category-p-1bac64c43062"></a>(RecSys 2024) **[A Multi-modal Modeling Framework for Cold-start Short-video Recommendation](https://doi.org/10.1145/3640457.3688098)**. [Year view](#year-p-1bac64c43062).

- <a id="category-p-35672dd5585b"></a>(IJCNN 2023) **[Cross-Modal Content Inference and Feature Enrichment for Cold-Start Recommendation](https://arxiv.org/pdf/2307.02761.pdf)**. [arXiv](https://arxiv.org/abs/2307.02761). [Year view](#year-p-35672dd5585b).

- <a id="category-p-a962583e2828"></a>(ICDE 2023) **[Automatic Fusion Network for Cold-start CVR Prediction with Explicit Multi-Level Representation](https://ieeexplore.ieee.org/document/10184698)**. [Code](https://github.com/Scarlett2333/autofuse). [Year view](#year-p-a962583e2828).

- <a id="category-p-57574a1f250e"></a>(AAAI 2022) **[SMINet: State-Aware Multi-Aspect Interests Representation Network for Cold-Start Users Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/20824/20583)**. [Code](https://github.com/wanjietao/Fliggy-SMINet-AAAI2022). [Year view](#year-p-57574a1f250e).

- <a id="category-p-a2b9a124d97f"></a>(Neurocomputing 2022) **[Binary Multi-Modal Matrix Factorization for Fast Item Cold-Start Recommendation](https://www.sciencedirect.com/science/article/pii/S0925231222009870)**. [Year view](#year-p-a2b9a124d97f).

- <a id="category-p-ae51845392fc"></a>(TKDE 2021) **[Multi-modal Discrete Collaborative Filtering for Efficient Cold-start Recommendation](https://www.zzmylq.com/data/tkde2021.pdf)**. [Year view](#year-p-ae51845392fc).

- <a id="category-p-138b6f379bfd"></a>(KDD 2021) **[A Semi-Personalized System for User Cold Start Recommendation on Music Streaming Apps](https://arxiv.org/pdf/2106.03819.pdf)**. [arXiv](https://arxiv.org/abs/2106.03819). [Code](https://github.com/deezer/semi_perso_user_cold_start). [Year view](#year-p-138b6f379bfd).

- <a id="category-p-a67d24189392"></a>(AAAI 2020) **[Multi-Feature Discrete Collaborative Filtering for Fast Cold-Start Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/5360/5216)**. [Year view](#year-p-a67d24189392).

- <a id="category-p-c5122e80ca95"></a>(TKDE 2020) **[Deep Pairwise Hashing for Cold-start Recommendation](https://arxiv.org/pdf/2011.00944)**. [arXiv](https://arxiv.org/abs/2011.00944). [Year view](#year-p-c5122e80ca95).

- <a id="category-p-57f144ff8317"></a>(SIGIR 2020) **[Content-aware Neural Hashing for Cold-start Recommendation](https://arxiv.org/pdf/2006.00617.pdf)**. [arXiv](https://arxiv.org/abs/2006.00617). [Code](https://github.com/casperhansen/NeuHash-CF). [Year view](#year-p-57f144ff8317).

- <a id="category-p-73509ce80121"></a>(BigData 2016) **[Solving Cold-Start Problem in Large-scale Recommendation Engines: A Deep Learning Approach](https://arxiv.org/pdf/1611.05480)**. [arXiv](https://arxiv.org/abs/1611.05480). [Year view](#year-p-73509ce80121).

- <a id="category-p-3739cb28a035"></a>(NeurIPS 2013) **[Deep Content-based Music Recommendation](https://proceedings.neurips.cc/paper/2013/file/b3ba8f1bee1238a2f37603d90b58898d-Paper.pdf)**. [Year view](#year-p-3739cb28a035).

- <a id="category-p-17bdc60a9d2f"></a>(KDD 2011) **[Collaborative Topic Modeling for Recommending Scientific Articles](https://doi.org/10.1145/2020408.2020480)**. [Year view](#year-p-17bdc60a9d2f).

<a id="category-c-generate"></a>
##### 🚩 Generative Completion and Uncertainty

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-b6270127536b"></a>(TOIS 2026) **[MDCD: Meta-Learning Driven Conditional Diffusion for User Cold-Start in Conversational Recommendation](https://doi.org/10.1145/3844506)**. [Year view](#year-p-b6270127536b).
  Conditional diffusion with meta-learning adapts conversational recommendations to new users.

- <a id="category-p-3249dfdae469"></a>(TOIS 2026) **[MDiffFR: Modality-Guided Diffusion Generation for Cold-start Items in Federated Recommendation](https://doi.org/10.1145/3843228)**. [arXiv](https://arxiv.org/abs/2512.24715). [Year view](#year-p-3249dfdae469).
  Modality-guided diffusion generates cold-item embeddings in federated recommendation.

- <a id="category-p-37bb375fb9c8"></a>(ECML PKDD 2026) **[DiffCold: A Diffusion-based Generative Model for Cold-Start Item Recommendation](https://doi.org/10.1007/978-3-032-37670-1_10)**. [arXiv](https://arxiv.org/abs/2606.12245). [Year view](#year-p-37bb375fb9c8).
  Content-conditioned diffusion reconstructs collaborative representations; diffusion itself is not an LLM.

- <a id="category-p-d7f319d10529"></a>(TOIS 2026) **[Divide-and-Conquer: Cold-Start Bundle Recommendation via Mixture of Diffusion Experts](https://doi.org/10.1145/3799250)**. [arXiv](https://arxiv.org/abs/2505.05035). [Year view](#year-p-d7f319d10529).
  Diffusion experts generate missing views of cold bundles.

- <a id="category-p-19a71398f16d"></a>(AAAI 2026) **[M^2VAE: Multi-Modal Multi-View Variational Autoencoder for Cold-start Item Recommendation](https://doi.org/10.1609/aaai.v40i17.38501)**. [arXiv](https://arxiv.org/abs/2508.00452). [Code](https://github.com/chuanhe1999/M2VAE). [Year view](#year-p-19a71398f16d).
  Multi-view variational generation and expert fusion model cold-item modalities.

- <a id="category-p-bd24ea6e994a"></a>(WSDM 2026) **[Enhanced Cold-Start Sequential Recommendation with Causal Diffusion Preference Modeling](https://doi.org/10.1145/3773966.3778026)**. [Year view](#year-p-bd24ea6e994a).
  Causal variables condition diffusion-generated preferences for cold sequential users.

- <a id="category-p-de91fb42cd21"></a>(CIKM 2025) **[Harnessing Light for Cold-Start Recommendations: Leveraging Epistemic Uncertainty to Enhance Performance in User-Item Interactions](https://doi.org/10.1145/3746252.3760793)**. [arXiv](https://arxiv.org/abs/2502.16256). [Code](https://github.com/EsiksonX/CREU). [Year view](#year-p-de91fb42cd21).
  Epistemic uncertainty measures and improves knowledge use in cold-start generation.

- <a id="category-p-850aef20117d"></a>(WWW Companion 2025) **[Personalized Diffusion Model Reshapes Cold-Start Bundle Recommendation](https://doi.org/10.1145/3701716.3735081)**. [arXiv](https://arxiv.org/abs/2505.14901). [Code](https://github.com/bt-nghia/DisCo). [Year view](#year-p-850aef20117d).
  Personalized diffusion generates representations for cold bundles.

- <a id="category-p-83d2939d9ed3"></a>(AAAI 2025) **[Addressing Cold-start Problem in Click-Through Rate Prediction via Supervised Diffusion Modeling](https://doi.org/10.1609/aaai.v39i12.33469)**. [arXiv](https://arxiv.org/abs/2504.06270). [Year view](#year-p-83d2939d9ed3).
  Supervised diffusion maps side features to warmed-up cold-item embeddings.

- <a id="category-p-deff778694d0"></a>(SIGIR 2001) **[Generative Models for Cold-Start Recommendations](https://www.andrewschein.com/publications/aispopung_rec.pdf)**. [Year view](#year-p-deff778694d0).

#### Data-Efficient Learning

<a id="category-c-meta_opt"></a>
##### 🚩 Meta-Learning Optimization

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-b0942da79212"></a>(ICDE 2026) **[User-Adaptive Meta-Learning for Cold-Start Medication Recommendation with Uncertainty Filtering](https://doi.org/10.1109/icde65706.2026.00298)**. [arXiv](https://arxiv.org/abs/2601.22820). [Year view](#year-p-b0942da79212).
  Uncertainty filtering improves adaptation to sparsely observed medication users.

- <a id="category-p-3ae2b2e00204"></a>(CIKM 2025) **[Meta-Adaptive Network for Effective Cold-Start Recommendation via Warm-Aware Representation Learning](https://doi.org/10.1145/3746252.3761508)**. [Year view](#year-p-3ae2b2e00204).
  A meta-adaptive warm-aware representation model addresses cold-start recommendation.

- <a id="category-p-3d20432bdb44"></a>(TOIS 2025) **[Dual-Adaptive Update Strategies-Enhanced Meta-Optimization for User Cold-Start Recommendation](https://doi.org/10.1145/3746634)**. [Code](https://github.com/XuHao-bit/DAUS). [Year view](#year-p-3d20432bdb44).
  Task-adaptive update objectives and hyperparameters improve few-shot user optimization.

- <a id="category-p-f3b9f47283a6"></a>(SIGIR 2023) **[A Preference Learning Decoupling Framework for User Cold-Start Recommendation](https://doi.org/10.1145/3539618.3591627)**. [Year view](#year-p-f3b9f47283a6).

- <a id="category-p-0b7c9c0ea83c"></a>(WWW 2022) **[PNMTA: A Pretrained Network Modulation and Task Adaptation Approach for User Cold-Start Recommendation](https://doi.org/10.1145/3485447.3511963)**. [Year view](#year-p-0b7c9c0ea83c).

- <a id="category-p-7450cb86d974"></a>(SIGIR 2021) **[FORM: Follow the Online Regularized Meta-Leader for Cold-Start Recommendation](https://doi.org/10.1145/3404835.3462831)**. [Year view](#year-p-7450cb86d974).

- <a id="category-p-1968b23d9d96"></a>(CIKM 2021) **[CMML: Contextual Modulation Meta Learning for Cold-Start Recommendation](https://arxiv.org/pdf/2108.10511.pdf)**. [arXiv](https://arxiv.org/abs/2108.10511). [Year view](#year-p-1968b23d9d96).

- <a id="category-p-f2e01903f27a"></a>(KDD 2020) **[MAMO: Memory-Augmented Meta-Optimization for Cold-start Recommendation](https://arxiv.org/pdf/2007.03183.pdf)**. [arXiv](https://arxiv.org/abs/2007.03183). [Code](https://github.com/dongmanqing/Code-for-MAMO). [Year view](#year-p-f2e01903f27a).

- <a id="category-p-7a874b4f071c"></a>(IJCNN 2019) **[Meta-Learning for User Cold-Start Recommendation](https://ieeexplore.ieee.org/document/8852100)**. [Year view](#year-p-7a874b4f071c).

- <a id="category-p-289beff33f4d"></a>(KDD 2019) **[MeLU: Meta-Learned User Preference Estimator for Cold-Start Recommendation](https://arxiv.org/pdf/1908.00413.pdf)**. [arXiv](https://arxiv.org/abs/1908.00413). [Code](https://github.com/hoyeoplee/MeLU). [Year view](#year-p-289beff33f4d).

<a id="category-c-meta_task"></a>
##### 🚩 Meta-Task Utilization

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-7f40df65a51d"></a>(ECAI 2025) **[Dynamic Task-Adaptive Meta Optimization for Cold-Start Recommendation](https://doi.org/10.3233/faia250924)**. [Year view](#year-p-7f40df65a51d).
  Dynamic user clustering and task-adaptive gradient aggregation personalize cold-start adaptation.

- <a id="category-p-c97f1e0f5036"></a>(KDD 2025) **[Online Item Cold-Start Recommendation with Popularity-Aware Meta-Learning](https://doi.org/10.1145/3690624.3709336)**. [arXiv](https://arxiv.org/abs/2411.11225). [Year view](#year-p-c97f1e0f5036).
  Popularity-defined tasks reweight content and behavior features for online cold items.

- <a id="category-p-c67ff71a880f"></a>(TKDE 2025) **[Dual Enhanced Meta-Learning With Adaptive Task Scheduler for Cold-Start Recommendation](https://doi.org/10.1109/tkde.2025.3529525)**. [Year view](#year-p-c67ff71a880f).
  Warm-space embedding augmentation and adaptive task scheduling improve cold-start meta-learning.

- <a id="category-p-f3ab5dc32137"></a>(CIKM 2023) **[Task-Difficulty-Aware Meta-Learning with Adaptive Update Strategies for User Cold-Start Recommendation](https://doi.org/10.1145/3583780.3615074)**. [Year view](#year-p-f3ab5dc32137).

- <a id="category-p-7462d12d2fd6"></a>(CIKM 2023) **[Modeling Preference as Weighted Distribution over Functions for User Cold-start Recommendation](https://doi.org/10.1145/3583780.3614972)**. [Code](https://github.com/xuan92ta/WDoF). [Year view](#year-p-7462d12d2fd6).

- <a id="category-p-cac450758f1b"></a>(CIKM 2023) **[Meta-Learning with Adaptive Weighted Loss for Imbalanced Cold-Start Recommendation](https://arxiv.org/pdf/2302.14640.pdf)**. [arXiv](https://arxiv.org/abs/2302.14640). [Code](https://github.com/YangYongJin/MELO). [Year view](#year-p-cac450758f1b).

- <a id="category-p-ea259ebf7705"></a>(SIGIR 2023) **[M2EU: Meta Learning for Cold-start Recommendation via Enhancing User Preference Estimation](https://doi.org/10.1145/3539618.3591719)**. [Code](https://github.com/zhenchaowu/M2EU). [Year view](#year-p-ea259ebf7705).

- <a id="category-p-2576a272ee64"></a>(CIKM 2022) **[Task Similarity Aware Meta Learning for Cold-Start Recommendation](https://doi.org/10.1145/3511808.3557709)**. [Year view](#year-p-2576a272ee64).

- <a id="category-p-30f4fc7209f7"></a>(WWW 2021) **[Task-adaptive Neural Process for User Cold-Start Recommendation](https://doi.org/10.1145/3442381.3449908)**. [Code](https://github.com/IIEdm/TaNP). [Year view](#year-p-30f4fc7209f7).

- <a id="category-p-e6df257babfc"></a>(AAAI 2021) **[Personalized Adaptive Meta Learning for Cold-start User Preference Prediction](https://ojs.aaai.org/index.php/AAAI/article/view/17287/17094)**. [Year view](#year-p-e6df257babfc).

<a id="category-c-meta_init"></a>
##### 🚩 Meta-Embedding Initialization

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-75c957fe8f4f"></a>(SIGIR 2021) **[Learning to Warm Up Cold Item Embeddings for Cold-start Recommendation with Meta Scaling and Shifting Networks](https://doi.org/10.1145/3404835.3462843)**. [Year view](#year-p-75c957fe8f4f).

- <a id="category-p-9c33bf045635"></a>(SIGIR 2019) **[Warm Up Cold-start Advertisements: Improving CTR Predictions via Learning to Learn ID Embeddings](https://doi.org/10.1145/3331184.3331268)**. [Code](https://github.com/Feiyang/MetaEmbedding). [Year view](#year-p-9c33bf045635).

<a id="category-c-meta_seq"></a>
##### 🚩 Sequential Meta-Learning

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-492935773606"></a>(TKDD 2026) **[MESA: Plugin Meta-Modulation for Transformer-Based Cold-Start Sequential Recommendation](https://doi.org/10.1145/3788282)**. [Code](https://github.com/Mushroom-cat/MESA). [Year view](#year-p-492935773606).
  Meta-modulation and interest experts adapt transformer recommenders to short new-user sequences.

- <a id="category-p-208cdb15231b"></a>(AAAI 2025) **[Counterfactual Task-augmented Meta-learning for Cold-start Sequential Recommendation](https://doi.org/10.1609/aaai.v39i12.33396)**. [Year view](#year-p-208cdb15231b).
  Counterfactual sequence tasks reduce the preference gap between regular and cold users.

- <a id="category-p-92b33d7ba59e"></a>(CIKM 2022) **[Multimodal Meta-Learning for Cold-Start Sequential Recommendation](https://doi.org/10.1145/3511808.3557101)**. [Code](https://github.com/Cleanspeech317/Multimodal-Meta-Learning-for-Cold-Start-Sequential-Recommendation). [Year view](#year-p-92b33d7ba59e).

- <a id="category-p-fb09d0be79c6"></a>(AAAI 2022) **[A Dynamic Meta-Learning Model for Time-Sensitive Cold-Start Recommendations](https://ojs.aaai.org/index.php/AAAI/article/view/20756/20515)**. [Code](https://github.com/ritmininglab/A-Dynamic-Meta-Learning-Model-for-Time-Sensitive-Cold-Start-Recommendations). [Year view](#year-p-fb09d0be79c6).

- <a id="category-p-335fb4746b01"></a>(SIGIR 2021) **[Sequential Recommendation for Cold-start Users with Meta Transitional Learning](https://arxiv.org/pdf/2107.06427.pdf)**. [arXiv](https://arxiv.org/abs/2107.06427). [Code](https://github.com/wangjlgz/MetaTL). [Year view](#year-p-335fb4746b01).

- <a id="category-p-b8e50556bea5"></a>(AAAI 2021) **[Cold-start Sequential Recommendation via Meta Learner](https://ojs.aaai.org/index.php/AAAI/article/view/16601/16408)**. [Year view](#year-p-b8e50556bea5).

### Graph Relations

#### Interaction Graph Enhancement

<a id="category-g-supp"></a>
##### 🚩 Supplementary Graph Relation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-fba1c02f00cd"></a>(WSDM 2026) **[EpicCBR: Item-Relation-Enhanced Dual-Scenario Contrastive Learning for Cold-Start Bundle Recommendation](https://doi.org/10.1145/3773966.3777993)**. [arXiv](https://arxiv.org/abs/2602.11680). [Code](https://github.com/alexlovecoding/EpicCBR). [Year view](#year-p-fba1c02f00cd).
  Adds item relations and dual-scenario contrastive objectives for cold bundles.

- <a id="category-p-0fdbd786639c"></a>(TKDD 2025) **[Causal Meta-learning with Multi-view Graphs for Cold-start Recommendation](https://doi.org/10.1145/3732943)**. [Year view](#year-p-0fdbd786639c).
  Multi-view item graphs provide relational knowledge to a causal adaptive meta-learner.

- <a id="category-p-53d5b5799343"></a>(ICASSP 2024) **[Mutual Information Assisted Graph Convolution Network for Cold-Start Recommendation](https://ieeexplore.ieee.org/abstract/document/10447656)**. [Year view](#year-p-53d5b5799343).

- <a id="category-p-196ae41a19c8"></a>(NeurIPS 2024) **[Fine Tuning Out-of-Vocabulary Item Recommendation with User Sequence Imagination](https://openreview.net/forum?id=JyWAFGCJPl&noteId=ZNXCeXIT2V)**. [Code](https://github.com/Ruochen1003/USIM). [Year view](#year-p-196ae41a19c8).

- <a id="category-p-ff311ac9299d"></a>(SIGIR 2024) **[Content-based Graph Reconstruction for Cold-start Item Recommendation](https://doi.org/10.1145/3626772.3657801)**. [Year view](#year-p-ff311ac9299d).

- <a id="category-p-e1bedf12708d"></a>(SIGIR 2023) **[Uncertainty-aware Consistency Learning for Cold-Start Item Recommendation](https://doi.org/10.1145/3539618.3592078)**. [Year view](#year-p-e1bedf12708d).

<a id="category-g-homo"></a>
##### 🚩 Homophily Network Relation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-0dacb8067782"></a>(arXiv 2026) **[PULSE: Socially-Aware User Representation Modeling Toward Parameter-Efficient Graph Collaborative Filtering](https://arxiv.org/abs/2601.14720)**. [Year view](#year-p-0dacb8067782). **Related context**.
  Social signals support recommendation for sparse or unseen user representations.

- <a id="category-p-a6583cdd8f75"></a>(TOIS 2025) **[C2lRec: Causal Contrastive Learning for User Cold-start Recommendation with Social Variables](https://doi.org/10.1145/3711858)**. [Year view](#year-p-a6583cdd8f75).
  Causal variables from social neighbors substitute for missing new-user histories.

- <a id="category-p-a6e33448d2f0"></a>(RecSys 2025) **[SocRipple: A Two-Stage Framework for Cold-Start Video Recommendations](https://arxiv.org/abs/2508.07241)**. *Accepted, author-reported*. [Year view](#year-p-a6e33448d2f0).
  Creator social connections bootstrap exposure, followed by neighbor-based expansion.

- <a id="category-p-edd13516bc1c"></a>(CIKM 2024) **[Mitigating Extreme Cold Start in Graph-based RecSys through Re-ranking](https://doi.org/10.1145/3627673.3680069)**. [Year view](#year-p-edd13516bc1c).

- <a id="category-p-e61988e27c99"></a>(SIGIR 2022) **[Socially-aware Dual Contrastive Learning for Cold-Start Recommendation](https://doi.org/10.1145/3477495.3531780)**. [Year view](#year-p-e61988e27c99).

- <a id="category-p-5defcc3ea39a"></a>(SIGIR 2021) **[Learning Graph Meta Embeddings for Cold-Start Ads in Click-Through Rate Prediction](https://doi.org/10.1145/3404835.3462879)**. [arXiv](https://arxiv.org/abs/2105.08909). [Code](https://github.com/oywtece/gme). [Year view](#year-p-5defcc3ea39a).

- <a id="category-p-77d667d6af4b"></a>(IJCAI 2021) **[Preference-Adaptive Meta-Learning for Cold-Start Recommendation](https://www.ijcai.org/proceedings/2021/0222.pdf)**. [Code](https://github.com/ustcbeuli/PAML). [Year view](#year-p-77d667d6af4b).

- <a id="category-p-82b387751a16"></a>(SIGIR 2021) **[Cluster-Based Bandits: Fast Cold-Start for Recommender System New Users](https://doi.org/10.1145/3404835.3463033)**. [Year view](#year-p-82b387751a16).

#### Graph Relation Extension

<a id="category-g-hetero"></a>
##### 🚩 Heterogeneous Graph Relation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-1d42c0c3938e"></a>(arXiv 2025) **[Privacy Preserving Inference of Personalized Content for Out of Matrix Users](https://arxiv.org/abs/2508.14905)**. [Year view](#year-p-1d42c0c3938e).
  Inductive graphs and text review features model unseen out-of-matrix users.

- <a id="category-p-d45baf7ff848"></a>(arXiv 2025) **[HyperMAN: Hypergraph-enhanced Meta-learning Adaptive Network for Next POI Recommendation](https://arxiv.org/abs/2503.22049)**. [Year view](#year-p-d45baf7ff848).
  Heterogeneous temporal, spatial, and preference hypergraphs combine with adaptive meta-learning for cold POIs.

- <a id="category-p-260aa0dad214"></a>(TOIS 2023) **[User Cold-Start Recommendation via Inductive Heterogeneous Graph Neural Network](https://doi.org/10.1145/3560487)**. [Year view](#year-p-260aa0dad214).

- <a id="category-p-f6dc9289a08e"></a>(CIKM 2022) **[GIFT: Graph-guIded Feature Transfer for Cold-Start Video Click-Through Rate Prediction](https://arxiv.org/pdf/2202.11525.pdf)**. [arXiv](https://arxiv.org/abs/2202.11525). [Year view](#year-p-f6dc9289a08e).

- <a id="category-p-3acb9694b1d5"></a>(SIGIR 2021) **[Privileged Graph Distillation for Cold Start Recommendation](https://arxiv.org/pdf/2105.14975.pdf)**. [arXiv](https://arxiv.org/abs/2105.14975). [Year view](#year-p-3acb9694b1d5).

- <a id="category-p-ea130cbe9a08"></a>(KDD 2021) **[Multi-view Denoising Graph Auto-Encoders on Heterogeneous Information Networks for Cold-start Recommendation](https://doi.org/10.1145/3447548.3467427)**. [Code](https://github.com/qianlima-lab/MvDGAE). [Year view](#year-p-ea130cbe9a08).

- <a id="category-p-4fbeaef88df8"></a>(KDD 2020) **[Meta-learning on Heterogeneous Information Networks for Cold-start Recommendation](https://yuanfulu.github.io/publication/KDD-MetaHIN.pdf)**. [Code](https://github.com/rootlu/MetaHIN). [Year view](#year-p-4fbeaef88df8).

- <a id="category-p-72fbf1d51910"></a>(SIGIR 2020) **[A Heterogeneous Graph Neural Model for Cold-start Recommendation](https://eprints.gla.ac.uk/215377/1/215377.pdf)**. [Year view](#year-p-72fbf1d51910).

<a id="category-g-attr"></a>
##### 🚩 Attributed Graph Relation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-462e33166b83"></a>(KDD 2024) **[Warming Up Cold-Start CTR Prediction by Learning Item-Specific Feature Interactions](https://arxiv.org/pdf/2407.10112)**. [arXiv](https://arxiv.org/abs/2407.10112). [Year view](#year-p-462e33166b83).

- <a id="category-p-8c3b6f930e71"></a>(RecSys 2023) **[Multi-task Item-attribute Graph Pre-training for Strict Cold-start Item Recommendation](https://doi.org/10.1145/3604915.3608806)**. [Code](https://github.com/YuweiCao-UIC/ColdGPT). [Year view](#year-p-8c3b6f930e71).

- <a id="category-p-8999e8e6b8f3"></a>(TKDE 2020) **[Attribute Graph Neural Networks for Strict Cold Start Recommendation](https://ieeexplore.ieee.org/abstract/document/9261110)**. [Year view](#year-p-8999e8e6b8f3).

<a id="category-g-kg"></a>
##### 🚩 Knowledge Graph Relation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-c23ed517fa3a"></a>(TETCI 2025) **[Embedding Guarantor: Knowledge-Enhanced Graph Learning for New Item Cold-Start Recommendation](https://doi.org/10.1109/tetci.2024.3516087)**. [Year view](#year-p-c23ed517fa3a).
  Knowledge-graph semantics support guaranteed embeddings and gated aggregation for new items.

- <a id="category-p-f52ca8b9360a"></a>(TORS 2025) **[Cold-Start Recommendation based on Knowledge Graph and Meta-Learning under Positive and Negative sampling](https://doi.org/10.1145/3654804)**. [Code](https://gitee.com/kyle-liao/crkm). [Year view](#year-p-f52ca8b9360a).
  Knowledge-graph positive/negative sampling and meta-learning support cold users and items.

- <a id="category-p-1b6919c9395c"></a>(Neurocomputing 2024) **[Meta-learning on Dynamic Node Clustering Knowledge Graph for Cold-start Recommendation](https://www.sciencedirect.com/science/article/pii/S0925231224009639)**. [Year view](#year-p-1b6919c9395c).

- <a id="category-p-50b472798417"></a>(TKDE 2022) **[MetaKG: Meta-Learning on Knowledge Graph for Cold-Start Recommendation](https://arxiv.org/pdf/2202.03851)**. [arXiv](https://arxiv.org/abs/2202.03851). [Code](https://github.com/ZJU-DAILY/MetaKG). [Year view](#year-p-50b472798417).

- <a id="category-p-6abeb02c18ca"></a>(WSDM 2021) **[Alleviating Cold-Start Problems in Recommendation through Pseudo-Labelling over Knowledge Graph](https://doi.org/10.1145/3437963.3441773)**. [Year view](#year-p-6abeb02c18ca).

#### Graph Aggregator Improvement

<a id="category-g-scope"></a>
##### 🚩 Aggregation Scope Expansion

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-5ec7fa772e30"></a>(CIKM 2023) **[Boosting Meta-Learning Cold-Start Recommendation with Graph Neural Network](https://doi.org/10.1145/3583780.3615283)**. [Year view](#year-p-5ec7fa772e30).

- <a id="category-p-1255bb997137"></a>(WSDM 2021) **[Pre-Training Graph Neural Networks for Cold-Start Users and Items Representation](https://doi.org/10.1145/3437963.3441738)**. [Year view](#year-p-1255bb997137).

<a id="category-g-aggregator"></a>
##### 🚩 Information Aggregator Augmentation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-4bb57bd5dcec"></a>(TKDE 2026) **[Towards Practical Large-scale Dynamical Heterogeneous Graph Embedding: Cold-start Resilient Recommendation](https://doi.org/10.1109/tkde.2026.3728237)**. [arXiv](https://arxiv.org/abs/2512.13120). [Year view](#year-p-4bb57bd5dcec).
  Scalable graph transformers and lightweight incremental embeddings incorporate new entities.

- <a id="category-p-199f6f07221c"></a>(arXiv 2026) **[Bridging the Semantic-Collaborative Gap: An Asymmetric Graph Architecture for Cold-Start Item Recommendation](https://arxiv.org/abs/2606.06225)**. [Year view](#year-p-199f6f07221c).
  Asymmetric graph propagation supports content-based cold-item serving.

- <a id="category-p-d2589eabde6e"></a>(EASE 2025) **[Bake Two Cakes with One Oven: RL for Defusing Popularity Bias and Cold-start in Third-Party Library Recommendations](https://arxiv.org/abs/2504.13772)**. *Accepted, author-reported*. [Year view](#year-p-d2589eabde6e).
  Graph aggregation models cold projects and libraries, with reinforcement learning for exposure bias.

- <a id="category-p-9cadb1d63a7b"></a>(JIIS 2024) **[Graph Attention Networks with Adaptive Neighbor Graph Aggregation for Cold-Start Recommendation](https://doi.org/10.1007/s10844-024-00888-3)**. [Year view](#year-p-9cadb1d63a7b).

- <a id="category-p-32558a9d13f4"></a>(TOIS 2023) **[A Multi-strategy-based Pre-training Method for Cold-start Recommendation](https://doi.org/10.1145/3544107)**. [Year view](#year-p-32558a9d13f4).

### Domain Information

#### Domain Knowledge Transfer

<a id="category-d-mapping"></a>
##### 🚩 Embedding Mapping

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-952265306b05"></a>(WWW 2026) **[S2CDR: Smoothing-Sharpening Process Model for Cross-Domain Recommendation](https://doi.org/10.1145/3774904.3792189)**. [arXiv](https://arxiv.org/abs/2603.02725). [Year view](#year-p-952265306b05).
  Graph differential smoothing and sharpening recover representations for cross-domain cold users.

- <a id="category-p-e1992816c294"></a>(KDD 2025) **[Exploring Preference-Guided Diffusion Model for Cross-Domain Recommendation](https://doi.org/10.1145/3690624.3709220)**. [arXiv](https://arxiv.org/abs/2501.11671). [Year view](#year-p-e1992816c294).
  Preference-guided diffusion transfers source histories to cold target-domain users.

- <a id="category-p-fd29a7c3673d"></a>(TSMC: Systems 2025) **[Sharpness-Aware Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1109/tsmc.2025.3549400)**. [arXiv](https://arxiv.org/abs/2408.01931). [Year view](#year-p-fd29a7c3673d).
  Sharpness-aware optimization improves mapping from source histories to cold target users.

- <a id="category-p-674b6b058990"></a>(ICDE 2025) **[Personalized Multi-Interest Modeling for Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1109/icde65448.2025.00305)**. [arXiv](https://arxiv.org/abs/2604.25732). [Year view](#year-p-674b6b058990).
  Neural processes and normalizing flows transfer multiple user interests to a cold target domain.

- <a id="category-p-a737163a9f26"></a>(COLING 2025) **[Integrating Group-based Preferences from Coarse to Fine for Cold-start Users Recommendation](https://aclanthology.org/2025.coling-main.153.pdf)**. [Code](https://github.com/sygogo/GRAPECDR). [Year view](#year-p-a737163a9f26).

- <a id="category-p-2f2397762c1d"></a>(SDM 2024) **[Vietoris-Rips Complex: A New Direction for Cross-Domain Cold-Start Recommendation](https://doi.org/10.1137/1.9781611978032.87)**. [Code](https://github.com/ajaykv1/VRCDR). [Year view](#year-p-2f2397762c1d).

- <a id="category-p-0110d0222b98"></a>(WSDM 2022) **[Personalized Transfer of User Preferences for Cross-domain Recommendation](https://doi.org/10.1145/3488560.3498392)**. [Code](https://github.com/easezyc/WSDM2022-PTUPCDR). [Year view](#year-p-0110d0222b98).

- <a id="category-p-65a2bff17dfd"></a>(CIKM 2022) **[FedCDR: Federated Cross-Domain Recommendation for Privacy-Preserving Rating Prediction](https://doi.org/10.1145/3511808.3557320)**. [Year view](#year-p-65a2bff17dfd).

- <a id="category-p-45706d1c4a84"></a>(SIGIR 2020) **[DCDIR: A Deep Cross-Domain Recommendation System for Cold Start Users in Insurance Domain](https://arxiv.org/pdf/2007.13316.pdf)**. [arXiv](https://arxiv.org/abs/2007.13316). [Year view](#year-p-45706d1c4a84).

- <a id="category-p-a28d030e22a8"></a>(ICDM Workshop 2020) **[Attentive-Feature Transfer based on Mapping for Cross-domain Recommendation](https://ieeexplore.ieee.org/abstract/document/9346486)**. [Year view](#year-p-a28d030e22a8).

- <a id="category-p-decb33963c66"></a>(SIGIR 2020) **[A Heterogeneous Information Network based Cross Domain Insurance Recommendation System for Cold Start Users](https://doi.org/10.1145/3397271.3401426)**. [Year view](#year-p-decb33963c66).

- <a id="category-p-8d1ddc57d8a3"></a>(CIKM 2019) **[Semi-Supervised Learning for Cross-Domain Recommendation to Cold-Start Users](https://doi.org/10.1145/3357384.3357914)**. [Year view](#year-p-8d1ddc57d8a3).

- <a id="category-p-99414ce5b043"></a>(AAAI 2018) **[Transferable Contextual Bandit for Cross-Domain Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/11699/11558)**. [Code](https://github.com/HCDM/BanditLib). [Year view](#year-p-99414ce5b043).

- <a id="category-p-f3c26fe8a893"></a>(IJCAI 2017) **[Cross-Domain Recommendation: An Embedding and Mapping Approach](https://static.aminer.cn/upload/pdf/program/59ae3c262bbe271c4c71f007_0.pdf)**. [Year view](#year-p-f3c26fe8a893).

<a id="category-d-connection"></a>
##### 🚩 Heterogeneous Connection

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-7c70d1aeb6dc"></a>(TMM 2024) **[Domain-Oriented Knowledge Transfer for Cross-Domain Recommendation](https://ieeexplore.ieee.org/abstract/document/10509785/)**. [Year view](#year-p-7c70d1aeb6dc).

- <a id="category-p-293c15b26537"></a>(AAAI 2023) **[REMIT: Reinforced Multi-Interest Transfer for Cross-Domain Recommendation](https://ojs.aaai.org/index.php/AAAI/article/view/26181/25953)**. [Code](https://github.com/mufusu21/REMIT). [Year view](#year-p-293c15b26537).

- <a id="category-p-e2c7f0d7e693"></a>(TKDE 2015) **[Social Recommendation with Cross-Domain Transferable Knowledge](https://pengcui.thumedialab.com/papers/TKDE-CrossDomain.pdf)**. [Year view](#year-p-e2c7f0d7e693).

- <a id="category-p-82014f2a753d"></a>(TKDD 2015) **[Improving Top-N Recommendation for Cold-Start Users via Cross-Domain Information](https://doi.org/10.1145/2724720)**. [Year view](#year-p-82014f2a753d).

<a id="category-d-process"></a>
##### 🚩 Learning Process

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-996d5c2cc263"></a>(arXiv 2026) **[Trinity: A Scenario-Aware Recommendation Framework for Large-Scale Cold-Start Users](https://arxiv.org/abs/2603.00502)**. [Year view](#year-p-996d5c2cc263).
  Combines transferred features, architecture, and stable updates for new users in a newly launched scenario.

- <a id="category-p-2044e620df13"></a>(WSDM 2026) **[Cold-Starting Podcast Ads and Promotions with Multi-Task Learning on Spotify](https://doi.org/10.1145/3773966.3779388)**. [arXiv](https://arxiv.org/abs/2601.02306). [Year view](#year-p-2044e620df13).
  Cross-objective transfer bootstraps podcast-ad recommendation.

- <a id="category-p-d50ff2a36b38"></a>(TOIS 2025) **[TCKT: Tree-Based Cross-domain Knowledge Transfer for Next POI Cold-Start Recommendation](https://doi.org/10.1145/3709137)**. [Year view](#year-p-d50ff2a36b38).
  Tree-based path generation and pretraining transfer third-party POI behavior across domains.

- <a id="category-p-ccf5f6f9b35c"></a>(SIGIR-AP 2025) **[MARCO: A Cooperative Knowledge Transfer Framework for Personalized Cross-domain Recommendations](https://arxiv.org/abs/2510.04508)**. *Accepted, author-reported*. [Code](https://github.com/xiewilliams/MARCO). [Year view](#year-p-ccf5f6f9b35c).
  Cooperative reinforcement learning controls multi-source cross-domain transfer.

- <a id="category-p-d65be3707523"></a>(AAAI 2025) **[Behavior Importance-Aware Graph Neural Architecture Search for Cross-Domain Recommendation](https://arxiv.org/abs/2504.07102)**. *Accepted, author-reported*. [Year view](#year-p-d65be3707523). **Related context**.
  Architecture search and source-behavior weighting improve cross-domain transfer under sparse interactions.

- <a id="category-p-e6aa0c0eb028"></a>(TMLR 2025) **[Solving the Cold Start Problem on One's Own as an End User via Preference Transfer](https://arxiv.org/abs/2502.12398)**. *Accepted, author-reported*. [Year view](#year-p-e6aa0c0eb028).
  End users transfer preferences across services without provider-side changes.

- <a id="category-p-b944a29788b9"></a>(RecSys 2024) **[Scene-wise Adaptive Network for Dynamic Cold-start Scenes Optimization in CTR Prediction](https://arxiv.org/pdf/2408.07278)**. [arXiv](https://arxiv.org/abs/2408.07278). [Code](https://github.com/ChrisLiiiii/SwAN). [Year view](#year-p-b944a29788b9).

- <a id="category-p-b9ca5b02afd2"></a>(WSDM 2024) **[CDRNP: Cross-Domain Recommendation to Cold-Start Users via Neural Process](https://arxiv.org/pdf/2401.12732.pdf)**. [arXiv](https://arxiv.org/abs/2401.12732). [Year view](#year-p-b9ca5b02afd2).

- <a id="category-p-b8802416961b"></a>(TOIS 2023) **[Contrastive Graph Prompt-tuning for Cross-domain Recommendation](https://doi.org/10.1145/3618298)**. [Year view](#year-p-b8802416961b).

- <a id="category-p-bef33154b167"></a>(TKDE 2022) **[Cross-Domain Meta-Learner for Cold-Start Recommendation](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9904902)**. [Year view](#year-p-bef33154b167).

- <a id="category-p-9aad3570b177"></a>(TKDE 2021) **[User-specific Adaptive Fine-tuning for Cross-domain Recommendations](https://arxiv.org/pdf/2106.07864)**. [arXiv](https://arxiv.org/abs/2106.07864). [Year view](#year-p-9aad3570b177).

- <a id="category-p-8a3807e01bdd"></a>(SIGIR 2021) **[Transfer-Meta Framework for Cross-domain Recommendation to Cold-Start Users](https://arxiv.org/pdf/2105.04785.pdf)**. [arXiv](https://arxiv.org/abs/2105.04785). [Year view](#year-p-8a3807e01bdd).

- <a id="category-p-d7439411c67a"></a>(TIST 2018) **[A Cross-Domain Recommendation Mechanism for Cold-Start Users Based on Partial Least Squares Regression](https://doi.org/10.1145/3231601)**. [Year view](#year-p-d7439411c67a).

- <a id="category-p-67a278a92424"></a>(TOIS 2016) **[Learning Informative Priors from Heterogeneous Domains to Improve Recommendation in Cold-Start User Domains](https://doi.org/10.1145/2976737)**. [Year view](#year-p-67a278a92424).

#### Domain Distribution Alignment

<a id="category-d-cf_align"></a>
##### 🚩 Collaborative Filtering Alignment

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-007289dc58fa"></a>(TKDE 2025) **[Making Non-Overlapping Matters: An Unsupervised Alignment Enhanced Cross-Domain Cold-Start Recommendation](https://doi.org/10.1109/tkde.2024.3511602)**. [Year view](#year-p-007289dc58fa).
  Prototype mixtures and unsupervised preference-distribution alignment exploit non-overlapping users.

- <a id="category-p-bf34930ccf65"></a>(WWW 2024) **[User Distribution Mapping Modelling with Collaborative Filtering for Cross Domain Recommendation](https://doi.org/10.1145/3589334.3645331)**. [Year view](#year-p-bf34930ccf65).

- <a id="category-p-bf5225cba5f0"></a>(KBS 2024) **[Heterogeneous graph contrastive learning for cold start cross-domain recommendation](https://www.sciencedirect.com/science/article/pii/S0950705124006889)**. [Year view](#year-p-bf5225cba5f0).

- <a id="category-p-51eb9df6b3de"></a>(WWW 2023) **[Cross-domain recommendation via user interest alignment](https://doi.org/10.1145/3543507.3583263)**. [Code](https://github.com/Data-Designer/COAST). [Year view](#year-p-51eb9df6b3de).

- <a id="category-p-12086ff6a73f"></a>(KDD 2022) **[Task-optimized User Clustering based on Mobile App Usage for Cold-start Recommendations](https://www.cs.ucdavis.edu/~hchen/paper/liu2022dauc.pdf)**. [Year view](#year-p-12086ff6a73f).

- <a id="category-p-8670c36ed1aa"></a>(CIKM 2021) **[Low-dimensional Alignment for Cross-Domain Recommendation](https://doi.org/10.1145/3459637.3482137)**. [Year view](#year-p-8670c36ed1aa).

<a id="category-d-feature_align"></a>
##### 🚩 Auxiliary Feature Alignment

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-9dc08ae1cedd"></a>(arXiv 2025) **[Modeling User Preferences as Distributions for Optimal Transport-Based Cross-Domain Recommendation under Non-Overlapping Settings](https://arxiv.org/abs/2508.16210)**. [Code](https://github.com/XiaoZY2000/dup-ot). [Year view](#year-p-9dc08ae1cedd).
  Optimal transport aligns distributions of review-based preferences without overlapping users.

- <a id="category-p-40ed31860c0c"></a>(TOIS 2025) **[Cold-start User Recommendation via Heterogeneous Domain Adaptation](https://doi.org/10.1145/3746637)**. [Year view](#year-p-40ed31860c0c).
  Heterogeneous domain adaptation matches user-feature and interaction distributions in a shared space.

- <a id="category-p-66f3c241cd1d"></a>(TKDE 2023) **[Contrastive Proxy Kernel Stein Path Alignment for Cross-Domain Cold-Start Recommendation](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10005854)**. [Year view](#year-p-66f3c241cd1d).

- <a id="category-p-f7148f2c9318"></a>(ICDE 2022) **[Contrastive Learning for Sequential Recommendation](https://arxiv.org/pdf/2010.14395)**. [arXiv](https://arxiv.org/abs/2010.14395). [Year view](#year-p-f7148f2c9318).

- <a id="category-p-bf9326fdec23"></a>(NeurIPS 2021) **[Leveraging Distribution Alignment via Stein Path for Cross-Domain Cold-Start Recommendation](https://proceedings.neurips.cc/paper/2021/file/a0443c8c8c3372d662e9173c18faaa2c-Paper.pdf)**. [Year view](#year-p-bf9326fdec23).

#### Domain-Invariant Representation Learning

<a id="category-d-disentangle"></a>
##### 🚩 Disentangled Representation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-300055c18b42"></a>(arXiv 2026) **[Context-Aware Disentanglement for Cross-Domain Sequential Recommendation: A Causal View](https://arxiv.org/abs/2604.07992)**. [Year view](#year-p-300055c18b42). **Related context**.
  Disentangles causal context across domains to address sparse transfer; strict cold-start evidence is not assumed.

- <a id="category-p-17846c1677d4"></a>(AAAI 2025) **[Domain-Level Disentanglement Framework Based on Information Enhancement for Cross-Domain Cold-Start Recommendation](https://doi.org/10.1609/aaai.v39i12.33361)**. [Year view](#year-p-17846c1677d4).
  Domain-level disentanglement and personalized adaptation reduce transfer bias for completely new users.

- <a id="category-p-755378cf7bd4"></a>(AAAI 2025) **[DisCo: Graph-Based Disentangled Contrastive Learning for Cold-Start Cross-Domain Recommendation](https://doi.org/10.1609/aaai.v39i11.33312)**. [arXiv](https://arxiv.org/abs/2412.15005). [Code](https://github.com/HourunLi/2025-AAAI-DisCo). [Year view](#year-p-755378cf7bd4).
  Intent-wise graph disentanglement and contrastive transfer reduce irrelevant source information.

- <a id="category-p-c99012960f71"></a>(WSDM 2024) **[Diff-MSR: A Diffusion Model Enhanced Paradigm for Cold-Start Multi-Scenario Recommendation](https://doi.org/10.1145/3616855.3635807)**. [Code](https://github.com/Applied-Machine-Learning-Lab/Diff-MSR). [Year view](#year-p-c99012960f71).

- <a id="category-p-95320fa296c9"></a>(WSDM 2023) **[Towards Universal Cross-Domain Recommendation](https://doi.org/10.1145/3539597.3570366)**. [Code](https://github.com/cjx96/UniCDR). [Year view](#year-p-95320fa296c9).

- <a id="category-p-ba41fa896072"></a>(TOIS 2023) **[Contrastive Multi-view Interest Learning for Cross-domain Sequential Recommendation](https://doi.org/10.1145/3632402)**. [Code](https://github.com/ZSHKJWBY/CMVCDR). [Year view](#year-p-ba41fa896072).

- <a id="category-p-bd63ad3d058d"></a>(CIKM 2022) **[Cross-domain Recommendation via Adversarial Adaptation](https://doi.org/10.1145/3511808.3557277)**. [Year view](#year-p-bd63ad3d058d).

- <a id="category-p-35d58b849a6d"></a>(IJCAI 2020) **[Internal and Contextual Attention Network for Cold-start Multi-channel Matching in Recommendation](https://www.ijcai.org/proceedings/2020/0379.pdf)**. [Code](https://github.com/zhijieqiu/ICAN). [Year view](#year-p-35d58b849a6d).

- <a id="category-p-fdff39c1c97f"></a>(TNNLS 2019) **[RecSys-DAN: Discriminative Adversarial Networks for Cross-Domain Recommender Systems](https://arxiv.org/pdf/1903.10794)**. [arXiv](https://arxiv.org/abs/1903.10794). [Year view](#year-p-fdff39c1c97f).

<a id="category-d-fuse"></a>
##### 🚩 Fusing Representation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-81ccb2696144"></a>(arXiv 2026) **[FLUID: From Ephemeral IDs to Multimodal Semantic Codes for Industrial-Scale Livestreaming Recommendation](https://arxiv.org/abs/2605.21832)**. [Year view](#year-p-81ccb2696144).
  Joint short-video/livestream multimodal training produces shared codes for ephemeral cold rooms; no LLM inference claim.

- <a id="category-p-2d578f008a5c"></a>(WWW 2025) **[Personalized Federated Recommendation for Cold-Start Users via Adaptive Knowledge Fusion](https://doi.org/10.1145/3696410.3714635)**. [Year view](#year-p-2d578f008a5c).
  Transfers user prototypes and aligned item knowledge from warm federated clients to new clients.

- <a id="category-p-dac3cc0835b0"></a>(TKDD 2024) **[A Dual Perspective Framework of Knowledge-correlation for Cross-domain Recommendation](https://doi.org/10.1145/3652520)**. [Year view](#year-p-dac3cc0835b0).

- <a id="category-p-b83755f45beb"></a>(ICDE 2022) **[Cross-Domain Recommendation to Cold-Start Users via Variational Information Bottleneck](https://arxiv.org/pdf/2203.16863.pdf)**. [arXiv](https://arxiv.org/abs/2203.16863). [Code](https://github.com/cjx96/CDRIB). [Year view](#year-p-b83755f45beb).

- <a id="category-p-25fe79722f20"></a>(CIKM 2020) **[Zero-Shot Heterogeneous Transfer Learning from Recommender Systems to Cold-Start Search Retrieval](https://doi.org/10.1145/3340531.3412752)**. [Year view](#year-p-25fe79722f20).

- <a id="category-p-6dc2e1886d8e"></a>(CIKM 2020) **[Dual Autoencoder Network with Swap Reconstruction for Cold-Start Recommendation](https://doi.org/10.1145/3340531.3412069)**. [Code](https://github.com/bbjy/DAN). [Year view](#year-p-6dc2e1886d8e).

- <a id="category-p-d0ec74c68e4e"></a>(SIGIR 2020) **[CATN: Cross-Domain Recommendation for Cold-Start Users via Aspect Transfer Network](https://arxiv.org/pdf/2005.10549.pdf)**. [arXiv](https://arxiv.org/abs/2005.10549). [Code](https://github.com/AkiraZC/CATN). [Year view](#year-p-d0ec74c68e4e).

- <a id="category-p-a7ba5ce575dc"></a>(WWW 2019) **[Preliminary Investigation of Alleviating User Cold-Start Problem in E-commerce with Deep Cross-Domain Recommender System](https://doi.org/10.1145/3308560.3316596)**. [Year view](#year-p-a7ba5ce575dc).

- <a id="category-p-342954cc61b0"></a>(AAAI 2019) **[Deeply Fusing Reviews and Contents for Cold Start Users in Cross-Domain Recommendation Systems](https://ojs.aaai.org/index.php/AAAI/article/view/3773/3651)**. [Year view](#year-p-342954cc61b0).

- <a id="category-p-8b9b0810766b"></a>(ICDM 2018) **[A General Cross-domain Recommendation Framework via Bayesian Neural Network](https://freshricardo.github.io/publications/ICDM.pdf)**. [Year view](#year-p-8b9b0810766b).

- <a id="category-p-dcf3a2dc3a97"></a>(WWW 2015) **[A Multi-View Deep Learning Approach for Cross Domain User Modeling in Recommendation Systems](https://doi.org/10.1145/2736277.2741667)**. [Year view](#year-p-dcf3a2dc3a97).

### World Knowledge from LLMs

#### LLMs as the Recommender System

<a id="category-l-prompt"></a>
##### 🚩 Prompting LLMs for Recommendation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-6778aa4edd2c"></a>(SIGIR 2026) **[ItemRAG: Item-Based Retrieval-Augmented Generation for LLM-Based Recommendation](https://doi.org/10.1145/3805712.3809942)**. [arXiv](https://arxiv.org/abs/2511.15141). [Code](https://github.com/kswoo97/ItemRAG). [Year view](#year-p-6778aa4edd2c).
  Item-level retrieval combines semantics and co-purchases to support cold candidates.

- <a id="category-p-c1490a658992"></a>(arXiv 2025) **[Do We Really Need SFT? Prompt-as-Policy over Knowledge Graphs for Cold-start Next POI Recommendation](https://arxiv.org/abs/2510.08012)**. [Year view](#year-p-c1490a658992).
  A bandit chooses knowledge-graph evidence for frozen-LLM prompting on inactive POI users.

- <a id="category-p-07ef72a68eed"></a>(EMNLP Workshop 2025) **[Enhancing Rating Prediction with Off-the-Shelf LLMs Using In-Context User Reviews](https://arxiv.org/abs/2510.00449)**. *Accepted, author-reported*. [Code](https://github.com/ynklab/rating-prediction-with-reviews). [Year view](#year-p-07ef72a68eed).
  In-context user reviews support rating prediction with limited personal data.

- <a id="category-p-f3c1dfef6812"></a>(COLING 2025) **[Taxonomy-Guided Zero-Shot Recommendations with LLMs](https://arxiv.org/pdf/2406.14043)**. [arXiv](https://arxiv.org/abs/2406.14043). [Code](https://github.com/yueqingliang1/TaxRec). [Year view](#year-p-f3c1dfef6812).

- <a id="category-p-5902234a75a3"></a>(WWW 2025) **[Keyword-driven Retrieval-Augmented Large Language Models for Cold-start User Recommendations](https://arxiv.org/pdf/2405.19612)**. [arXiv](https://arxiv.org/abs/2405.19612). [Year view](#year-p-5902234a75a3).

- <a id="category-p-6f6e2fbcbecf"></a>(CAI 2024) **[Where to Move Next: Zero-shot Generalization of LLMs for Next POI Recommendation](https://ieeexplore.ieee.org/document/10605522)**. [Code](https://github.com/LLMMove/LLMMove). [Year view](#year-p-6f6e2fbcbecf).

- <a id="category-p-f93d6dbcedcd"></a>(arXiv 2024) **[Rec-GPT4V: Multimodal Recommendation with Large Vision-Language Models](https://arxiv.org/pdf/2402.08670)**. [arXiv](https://arxiv.org/abs/2402.08670). [Year view](#year-p-f93d6dbcedcd).

- <a id="category-p-c743cf31cbde"></a>(SIGIR Workshop 2024) **[RAGSys: Item-Cold-Start Recommender as RAG System](https://doi.org/10.1145/3626772.3657984)**. [Year view](#year-p-c743cf31cbde).

- <a id="category-p-b3d506adf14e"></a>(SIGIR 2024) **[Large Language Models for Next Point-of-Interest Recommendation](https://doi.org/10.1145/3626772.3657840)**. [Code](https://github.com/neolifer/LLM4POI). [Year view](#year-p-b3d506adf14e).

- <a id="category-p-f8f69b0d6a93"></a>(arXiv 2024) **[Large Language Models as Conversational Movie Recommenders: A User Study](https://arxiv.org/pdf/2404.19093)**. [arXiv](https://arxiv.org/abs/2404.19093). [Year view](#year-p-f8f69b0d6a93).

- <a id="category-p-7c810dd9ef8c"></a>(ECIR 2024) **[Large Language Models are Zero-Shot Rankers for Recommender Systems](https://arxiv.org/pdf/2305.08845)**. [arXiv](https://arxiv.org/abs/2305.08845). [Code](https://github.com/RUCAIBox/LLMRank). [Year view](#year-p-7c810dd9ef8c).

- <a id="category-p-e6ae5c0e8b7b"></a>(WWW 2024) **[Could Small Language Models Serve as Recommenders? Towards Data-centric Cold-start Recommendation](https://doi.org/10.1145/3589334.3645671)**. [Code](https://github.com/JacksonWuxs/PromptRec). [Year view](#year-p-e6ae5c0e8b7b).

- <a id="category-p-acec1dfa05b8"></a>(arXiv 2024) **[CoRAL: Collaborative Retrieval-Augmented Large Language Models Improve Long-tail Recommendation](https://arxiv.org/pdf/2403.06447)**. [arXiv](https://arxiv.org/abs/2403.06447). [Year view](#year-p-acec1dfa05b8).

- <a id="category-p-0ce3ebfa698b"></a>(arXiv 2023) **[Zero-Shot Next-Item Recommendation using Large Pretrained Language Models](https://arxiv.org/pdf/2304.03153)**. [arXiv](https://arxiv.org/abs/2304.03153). [Code](https://github.com/AGI-Edgerunners/LLM-Next-Item-Rec). [Year view](#year-p-0ce3ebfa698b).

- <a id="category-p-f5612b4211bb"></a>(RecSys 2023) **[Uncovering ChatGPT’s Capabilities in Recommender Systems](https://doi.org/10.1145/3604915.3610646)**. [Code](https://github.com/rainym00d/LLM4RS). [Year view](#year-p-f5612b4211bb).

- <a id="category-p-13d1cc7b5282"></a>(RecSys 2023) **[Retrieval-augmented Recommender System: Enhancing Recommender Systems with Large Language Models](https://doi.org/10.1145/3604915.3608889)**. [Year view](#year-p-13d1cc7b5282).

- <a id="category-p-505a891bf8bb"></a>(CIKM 2023) **[Large Language Models as Zero-Shot Conversational Recommenders](https://doi.org/10.1145/3583780.3614949)**. [Code](https://github.com/AaronHeee/LLMs-as-Zero-Shot-Conversational-RecSys). [Year view](#year-p-505a891bf8bb).

- <a id="category-p-de7e402515ae"></a>(RecSys 2023) **[Large Language Models are Competitive Near Cold-start Recommenders for Language- and Item-based Preferences](https://doi.org/10.1145/3604915.3608845)**. [Year view](#year-p-de7e402515ae).

- <a id="category-p-b1f3d02bab3a"></a>(RecSys 2023) **[Large Language Model Augmented Narrative Driven Recommendations](https://doi.org/10.1145/3604915.3608829)**. [Year view](#year-p-b1f3d02bab3a).

- <a id="category-p-b4418fe1d0fd"></a>(EMNLP 2023) **[LLM4Vis: Explainable Visualization Recommendation using ChatGPT](https://aclanthology.org/2023.emnlp-industry.64.pdf)**. [Code](https://github.com/demoleiwang/LLM4Vis). [Year view](#year-p-b4418fe1d0fd).

- <a id="category-p-999c81dc7fa4"></a>(CIKM Workshop 2023) **[Is ChatGPT a Good Recommender? A Preliminary Study](https://arxiv.org/pdf/2304.10149)**. [arXiv](https://arxiv.org/abs/2304.10149). [Code](https://github.com/williamliujl/LLMRec). [Year view](#year-p-999c81dc7fa4).

- <a id="category-p-4468a344baf6"></a>(ECIR 2022) **[Zero-Shot Recommendation as Language Modeling](https://arxiv.org/pdf/2112.04184)**. [arXiv](https://arxiv.org/abs/2112.04184). [Code](https://github.com/sileod/language-model-recommendation). [Year view](#year-p-4468a344baf6).

<a id="category-l-tune"></a>
##### 🚩 Efficient Tuning LLMs for Recommendation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-82b3eac2a1c4"></a>(AAAI 2026) **[RecCocktail: A Generalizable and Efficient Framework for LLM-Based Recommendation](https://arxiv.org/abs/2502.08271)**. *Accepted, author-reported*. [Code](https://github.com/1149722739/RecCocktail). [Year view](#year-p-82b3eac2a1c4).
  Combines general and domain-specific LoRA modules for warm and cold recommendation.

- <a id="category-p-9688c2cfadf3"></a>(RecSys 2025) **[Not Just What, But When: Integrating Irregular Intervals to LLM for Sequential Recommendation](https://arxiv.org/abs/2507.23209)**. [Code](https://github.com/sony/ds-research-code/tree/master/recsys25-IntervalLLM). [Year view](#year-p-9688c2cfadf3).
  Time-interval attention enhances LLM sequential recommendation and defines an interval-cold evaluation.

- <a id="category-p-53d2e08a6f62"></a>(arXiv 2024) **[XRec: Large Language Models for Explainable Recommendation](https://arxiv.org/pdf/2406.02377)**. [arXiv](https://arxiv.org/abs/2406.02377). [Code](https://github.com/HKUDS/XRec). [Year view](#year-p-53d2e08a6f62).

- <a id="category-p-f724ca2dc19d"></a>(ACL 2024) **[Text-like Encoding of Collaborative Information in Large Language Models for Recommendation](https://aclanthology.org/2024.acl-long.497.pdf)**. [Code](https://github.com/zyang1580/BinLLM). [Year view](#year-p-f724ca2dc19d).

- <a id="category-p-f8bf6e4cad04"></a>(arXiv 2024) **[Prompting Large Language Models for Recommender Systems: A Comprehensive Framework and Empirical Analysis](https://arxiv.org/pdf/2401.04997)**. [arXiv](https://arxiv.org/abs/2401.04997). [Year view](#year-p-f8bf6e4cad04).

- <a id="category-p-cc35d1bbcc4b"></a>(RecSys 2024) **[Prompt Tuning for Item Cold-start Recommendation](https://doi.org/10.1145/3640457.3688126)**. [Code](https://github.com/PROMOREC/PROMO). [Year view](#year-p-cc35d1bbcc4b).

- <a id="category-p-a1466fc588f4"></a>(WWW 2024) **[NoteLLM: A Retrievable Large Language Model for Note Recommendation](https://doi.org/10.1145/3589335.3648314)**. [Year view](#year-p-a1466fc588f4).

- <a id="category-p-ac46dd4e18f7"></a>(arXiv 2024) **[NoteLLM-2: Multimodal Large Representation Models for Recommendation](https://arxiv.org/pdf/2405.16789)**. [arXiv](https://arxiv.org/abs/2405.16789). [Year view](#year-p-ac46dd4e18f7).

- <a id="category-p-4ec7f6db0018"></a>(arXiv 2024) **[Leveraging LLM Reasoning Enhances Personalized Recommender Systems](https://arxiv.org/pdf/2408.00802)**. [arXiv](https://arxiv.org/abs/2408.00802). [Year view](#year-p-4ec7f6db0018).

- <a id="category-p-55ae50b056fb"></a>(KDD 2024) **[Large Language Models meet Collaborative Filtering: An Efficient All-round LLM-based Recommender System](https://doi.org/10.1145/3637528.3671931)**. [Code](https://github.com/ghdtjr/A-LLMRec). [Year view](#year-p-55ae50b056fb).

- <a id="category-p-ff9b8c2a9476"></a>(SIGIR 2024) **[IDGenRec: LLM-RecSys Alignment with Textual ID Learning](https://doi.org/10.1145/3626772.3657821)**. [Code](https://github.com/agiresearch/IDGenRec). [Year view](#year-p-ff9b8c2a9476).

- <a id="category-p-bf01b9789d1a"></a>(arXiv 2024) **[Exploring User Retrieval Integration towards Large Language Models for Cross-Domain Sequential Recommendation](https://arxiv.org/pdf/2406.03085)**. [arXiv](https://arxiv.org/abs/2406.03085). [Code](https://github.com/TingJShen/URLLM). [Year view](#year-p-bf01b9789d1a).

- <a id="category-p-e17332bffca5"></a>(KDD 2024) **[Bridging Items and Language: A Transition Paradigm for Large Language Model-Based Recommendation](https://doi.org/10.1145/3637528.3671884)**. [Code](https://github.com/Linxyhaha/TransRec). [Year view](#year-p-e17332bffca5).

- <a id="category-p-f77a6a4b4fc2"></a>(RecSys 2023) **[TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation](https://doi.org/10.1145/3604915.3608857)**. [Code](https://github.com/SAI990323/TALLRec). [Year view](#year-p-f77a6a4b4fc2).

- <a id="category-p-c2b120a043e3"></a>(RecSys 2023) **[Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5)](https://doi.org/10.1145/3523227.3546767)**. [Code](https://github.com/jeykigung/P5). [Year view](#year-p-c2b120a043e3).

- <a id="category-p-e63bb741b443"></a>(CIKM 2023) **[Prompt Distillation for Efficient LLM-based Recommendation](https://lileipisces.github.io/files/CIKM23-POD-paper.pdf)**. [Code](https://github.com/lileipisces/POD). [Year view](#year-p-e63bb741b443).

- <a id="category-p-05c86cec14f4"></a>(arXiv 2023) **[Leveraging Large Language Models for Pre-trained Recommender Systems](https://arxiv.org/pdf/2308.10837)**. [arXiv](https://arxiv.org/abs/2308.10837). [Year view](#year-p-05c86cec14f4).

- <a id="category-p-48a71477f19a"></a>(arXiv 2023) **[CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation](https://arxiv.org/pdf/2310.19488)**. [arXiv](https://arxiv.org/abs/2310.19488). [Code](https://github.com/zyang1580/CoLLM). [Year view](#year-p-48a71477f19a).

<a id="category-l-reason"></a>
##### 🚩 Reasoning and Post-training

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-2fcab1016089"></a>(ACL Findings 2026) **[ReasonRec: A Reasoning-Augmented Multimodal Agent for Unified Recommendation](https://doi.org/10.18653/v1/2026.findings-acl.391)**. [arXiv](https://arxiv.org/abs/2606.28357). [Year view](#year-p-2fcab1016089).
  Multimodal reasoning and curriculum learning target cold and long-tail recommendation.

- <a id="category-p-651450827ef7"></a>(arXiv 2026) **[LLM-HYPER: Generative CTR Modeling for Cold-Start Ad Personalization via LLM-Based Hypernetworks](https://arxiv.org/abs/2604.12096)**. [Year view](#year-p-651450827ef7).
  Language-model hypernetworks generate CTR parameters for new ads with few-shot reasoning.

- <a id="category-p-e77039901387"></a>(arXiv 2026) **[Reasoning-guided Collaborative Filtering with Language Models for Explainable Recommendation](https://arxiv.org/abs/2602.05544)**. [Year view](#year-p-e77039901387).
  Transfers collaborative knowledge into language-model reasoning for cold and zero-shot recommendation.

- <a id="category-p-74e8f5dc7680"></a>(WWW 2026) **[LLM Reasoning for Cold-Start Item Recommendation](https://arxiv.org/abs/2511.18261)**. *Accepted, author-reported*. [Year view](#year-p-74e8f5dc7680).
  Fine-tuned LLM reasoning improves Netflix cold-item recommendation.

- <a id="category-p-d3f2e3b9754b"></a>(arXiv 2025) **[AdaRec: Adaptive Recommendation with LLMs via Narrative Profiling and Dual-Channel Reasoning](https://arxiv.org/abs/2511.07166)**. [Year view](#year-p-d3f2e3b9754b).
  Narrative profiles and dual-channel reasoning enable few-shot recommendation.

#### LLMs as the Knowledge Enhancer: Representation Enhancement

<a id="category-l-modality"></a>
##### 🚩 Modality-Enhanced Representation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-d516babdd552"></a>(RecSys 2026) **[IDProxy: CTR Prediction with Multimodal LLMs for Cold-Start Recommendation at Xiaohongshu](https://doi.org/10.1145/3773078.3831874)**. [arXiv](https://arxiv.org/abs/2603.01590). [Year view](#year-p-d516babdd552).
  Multimodal LLM representations act as ID proxies for cold-item CTR prediction.

- <a id="category-p-2e68c691837c"></a>(arXiv 2026) **[LLM-Derived Priors for Thompson Sampling in Cold-Start Comment Recommendation](https://arxiv.org/abs/2608.03382)**. [Year view](#year-p-2e68c691837c).
  LLM-derived semantic priors initialize a cold-comment bandit.

- <a id="category-p-e52844578ebb"></a>(WWW 2026) **[AlphaFree: Recommendation Free from Users, IDs, and GNNs](https://doi.org/10.1145/3774904.3792355)**. [arXiv](https://arxiv.org/abs/2603.02653). [Year view](#year-p-e52844578ebb). **Related context**.
  Pretrained language representations replace IDs and support user-free inference; related generalization mechanism.

- <a id="category-p-99ce6651c4f6"></a>(CIKM 2025) **[BiListing: Modality Alignment for Listings](https://doi.org/10.1145/3746252.3761577)**. [arXiv](https://arxiv.org/abs/2508.20396). [Year view](#year-p-99ce6651c4f6).
  Language and vision-language models align listing text and photos for cold inventory.

- <a id="category-p-cae265bbf42e"></a>(SIGIR 2025) **[AlphaFuse: Learn ID Embeddings for Sequential Recommendation in Null Space of Language Embeddings](https://doi.org/10.1145/3726302.3729894)**. [arXiv](https://arxiv.org/abs/2504.19218). [Code](https://github.com/Hugo-Chinn/AlphaFuse). [Year view](#year-p-cae265bbf42e).
  Language-guided null-space learning preserves semantics and improves cold-user evaluation.

- <a id="category-p-d672a1775351"></a>(EMNLP Industry 2025) **[LLMInit: A Free Lunch from Large Language Models for Selective Initialization of Recommendation](https://arxiv.org/abs/2503.01814)**. *Accepted, author-reported*. [Code](https://github.com/DavidZWZ/LLMInit). [Year view](#year-p-d672a1775351).
  Selective initialization distills pretrained language embeddings into lightweight recommendation models.

- <a id="category-p-4b7604c8aef4"></a>(arXiv 2024) **[General Item Representation Learning for Cold-start Content Recommendations](https://arxiv.org/pdf/2404.13808)**. [arXiv](https://arxiv.org/abs/2404.13808). [Year view](#year-p-4b7604c8aef4).

- <a id="category-p-5241cb19ff6a"></a>(WWW 2024) **[Enhancing Sequential Recommendation via LLM-based Semantic Embedding Learning](https://doi.org/10.1145/3589335.3648307)**. [Year view](#year-p-5241cb19ff6a).

- <a id="category-p-25a0347c876f"></a>(arXiv 2024) **[EasyRec: Simple yet Effective Language Models for Recommendation](https://arxiv.org/pdf/2408.08821)**. [arXiv](https://arxiv.org/abs/2408.08821). [Year view](#year-p-25a0347c876f).

- <a id="category-p-972f101a6f9c"></a>(arXiv 2023) **[One Model for All: Large Language Models are Domain-Agnostic Recommendation Systems](https://arxiv.org/pdf/2310.14304)**. [arXiv](https://arxiv.org/abs/2310.14304). [Year view](#year-p-972f101a6f9c).

- <a id="category-p-b325d16240be"></a>(CIKM 2023) **[An Unified Search and Recommendation Foundation Model for Cold-Start Scenario](https://arxiv.org/pdf/2309.08939.pdf)**. [arXiv](https://arxiv.org/abs/2309.08939). [Year view](#year-p-b325d16240be).

<a id="category-l-domain"></a>
##### 🚩 Domain-Enhanced Representation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-def6634118bd"></a>(arXiv 2026) **[Mind the Gap: Bridging Behavioral Silos with LLMs in Multi-Vertical Recommendations](https://arxiv.org/abs/2606.06779)**. [Year view](#year-p-def6634118bd).
  LLM retrieval-augmented features transfer restaurant preferences to new retail verticals.

- <a id="category-p-d26cc3c1cb37"></a>(arXiv 2026) **[Bridging Short Videos and Live Streams: Reasoning-Guided Multimodal LLMs for Cross-Domain Representation Learning](https://arxiv.org/abs/2606.04448)**. [Year view](#year-p-d26cc3c1cb37).
  Reasoning language models transfer short-video preferences to livestreams.

- <a id="category-p-f3470136232d"></a>(arXiv 2026) **[SemaCDR: LLM-Powered Transferable Semantics for Cross-Domain Sequential Recommendation](https://arxiv.org/abs/2604.09551)**. [Year view](#year-p-f3470136232d).
  LLM semantic representations bridge recommendation domains.

- <a id="category-p-5ec5b1c0b7db"></a>(arXiv 2025) **[Leveraging Multimodal Data and Side Users for Diffusion Cross-Domain Recommendation](https://arxiv.org/abs/2507.04000)**. [Year view](#year-p-5ec5b1c0b7db).
  LLM multimodal profiles condition diffusion transfer to cold target-domain users.

<a id="category-l-semantic"></a>
##### 🚩 Semantic Identifiers and Generative Recommendation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-d50bbc0ee5e3"></a>(RecSys 2026) **[GenPage: Towards End-to-End Generative Homepage Construction at Netflix](https://doi.org/10.1145/3773078.3831915)**. [arXiv](https://arxiv.org/abs/2606.31031). [Year view](#year-p-d50bbc0ee5e3).
  Generative page recommendation includes cold-start item generalization.

- <a id="category-p-6eab0608b78d"></a>(RecSys 2026) **[Towards Generalizable and Efficient Large-Scale Generative Recommenders](https://doi.org/10.1145/3773078.3831905)**. [arXiv](https://arxiv.org/abs/2605.23312). [Year view](#year-p-6eab0608b78d).
  Generative retrieval combines semantic item representations and collaborative masking for generalization.

- <a id="category-p-1369f09000d2"></a>(arXiv 2026) **[VaLiDRec: Variable-Length LLM-Aligned Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2607.25209)**. [Year view](#year-p-1369f09000d2).
  Variable-length LLM-aligned semantic IDs support zero-shot cold items.

- <a id="category-p-6f2ee18d7cf1"></a>(SIGIR 2026) **[Beyond Item IDs: Scaling Short-Form-Video Recommendation via Semantic-Native Long Sequence Modeling](https://doi.org/10.1145/3805712.3808503)**. [arXiv](https://arxiv.org/abs/2606.07546). [Year view](#year-p-6f2ee18d7cf1).
  Semantic-native generative recommendation shares prefixes across new short videos; related generative architecture.

- <a id="category-p-ed31d76d268d"></a>(SIGIR 2026) **[GenRecEdit: Adapting Model Editing for Generative Recommendation with Cold-Start Items](https://doi.org/10.1145/3805712.3809662)**. [arXiv](https://arxiv.org/abs/2603.14259). [Year view](#year-p-ed31d76d268d).
  Model editing incorporates previously unseen items into a generative recommender.

- <a id="category-p-95865b81ca40"></a>(SIGIR 2026) **[Universal Item Tokenization for Transferable Generative Recommendation](https://doi.org/10.1145/3805712.3809720)**. [arXiv](https://arxiv.org/abs/2504.04405). [Year view](#year-p-95865b81ca40). **Related context**.
  Multimodal universal tokenization transfers across recommendation domains.

- <a id="category-p-435051fa9de4"></a>(SIGIR 2026) **[Differentiable Semantic ID for Generative Recommendation](https://doi.org/10.1145/3805712.3809641)**. [arXiv](https://arxiv.org/abs/2601.19711). [Code](https://github.com/junchen-fu/DIGER). [Year view](#year-p-435051fa9de4). **Related context**.
  Differentiable semantic indexing is related generative methodology; the author repository documents a gradient fix.

- <a id="category-p-83e2ee6efc55"></a>(NeurIPS 2026) **[Rethinking Semantic ID Construction for Generative Recommendation: SimHash with Parallel Decoding and Semantic Alignment](https://arxiv.org/abs/2610.07402)**. *Accepted, author-reported*. [Code](https://github.com/KevinC2015/Flash). [Year view](#year-p-83e2ee6efc55).
  Semantic identifiers and parallel decoding; includes cold-item generalization. Related generative architecture, not evidence that every component uses an LLM.

- <a id="category-p-00dd185f3120"></a>(RecSys 2026) **[EGR: Embedding-Native Generative Retrieval with a Shared LLM](https://arxiv.org/abs/2607.23038)**. *Accepted, author-reported*. [Year view](#year-p-00dd185f3120).
  Embedding-native generative retrieval uses a shared language model for cold ads.

- <a id="category-p-06384c59994c"></a>(ACL Industry 2026) **[Intent-Driven Semantic ID Generation for Grounded Conversational News Recommendation](https://arxiv.org/abs/2605.07613)**. *Accepted, author-reported*. [Year view](#year-p-06384c59994c).
  Intent and semantic-ID grounding support conversational news recommendation for profile-only users.

- <a id="category-p-ebd301962460"></a>(CIKM 2025) **[MI4Rec: Pretrained Language Model based Cold-Start Recommendation with Meta-Item Embeddings](https://doi.org/10.1145/3746252.3761313)**. [Code](https://github.com/zhengzaiyi/MI4Rec). [Year view](#year-p-ebd301962460).
  Meta-item tokens aggregated by an LLM encoder generalize to newly introduced items.

- <a id="category-p-0117bdd42c9f"></a>(arXiv 2025) **[Purely Semantic Indexing for LLM-based Generative Recommendation and Retrieval](https://arxiv.org/abs/2509.16446)**. [Year view](#year-p-0117bdd42c9f).
  Unique purely semantic identifiers improve generative recommendation, including cold items.

- <a id="category-p-e77b74a9ab7c"></a>(KDD 2025) **[Generating Long Semantic IDs in Parallel for Recommendation](https://doi.org/10.1145/3711896.3736979)**. [arXiv](https://arxiv.org/abs/2506.05781). [Code](https://github.com/facebookresearch/RPG_KDD2025). [Year view](#year-p-e77b74a9ab7c). **Related context**.
  Parallel long semantic IDs improve expressiveness and inference; related generative mechanism.

- <a id="category-p-f252ee2e464e"></a>(SIGIR 2025) **[Generative Recommender with End-to-End Learnable Item Tokenization](https://doi.org/10.1145/3726302.3729989)**. [arXiv](https://arxiv.org/abs/2409.05546). [Year view](#year-p-f252ee2e464e). **Related context**.
  End-to-end tokenization aligns item codes and generative recommendation; methodological background, not a strict cold-start claim.

- <a id="category-p-54cf089cc440"></a>(arXiv 2025) **[GLoSS: Generative Language Models with Semantic Search for Sequential Recommendation](https://arxiv.org/abs/2506.01910)**. [Code](https://github.com/krishnacharya/GLoSS). [Year view](#year-p-54cf089cc440).
  LoRA-tuned language generation and semantic retrieval are evaluated on sparse user segments.

- <a id="category-p-7851715a9e75"></a>(arXiv 2025) **[Order-agnostic Identifier for Large Language Model-based Generative Recommendation](https://arxiv.org/abs/2502.10833)**. [Year view](#year-p-7851715a9e75).
  Order-agnostic set identifiers support LLM generative recommendation and explicit cold-item ranking.

- <a id="category-p-5a630c496e1d"></a>(EMNLP 2025) **[RecGPT: A Foundation Model for Sequential Recommendation](https://doi.org/10.18653/v1/2025.emnlp-main.513)**. [arXiv](https://arxiv.org/abs/2506.06270). [Year view](#year-p-5a630c496e1d).
  Text-derived semantic tokens support zero-shot sequential recommendation across domains.

#### LLMs as the Knowledge Enhancer: Relation Augmentation

<a id="category-l-simulation"></a>
##### 🚩 Behavior Simulation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-91b4530e1454"></a>(TOIS 2026) **[Filtering LLM-Synthesized Data for Cold-Start Recommendation: A Progressive Influence Function Approach](https://doi.org/10.1145/3849805)**. [Year view](#year-p-91b4530e1454).
  Progressive influence filtering removes harmful LLM-synthesized cold-start training examples.

- <a id="category-p-c56f828bcfd9"></a>(TOIS 2026) **[Synergizing Large Language Model and Knowledge Graph for Cold-Start Recommendation](https://doi.org/10.1145/3830081)**. [Year view](#year-p-c56f828bcfd9).
  Knowledge-graph grounding and LLM representations jointly generate cold-item interactions.

- <a id="category-p-3e70357c217f"></a>(KDD 2026) **[SetLLM: Set Large Language Model for Cold-Start Item Recommendation](https://doi.org/10.1145/3770855.3817707)**. [Year view](#year-p-3e70357c217f).
  LLM set generation creates interaction subsets for cold items, refined by preference optimization.

- <a id="category-p-8cc77482f505"></a>(arXiv 2025) **[Selecting User Histories to Generate LLM Users for Cold-Start Item Recommendation](https://arxiv.org/abs/2511.21989)**. [Year view](#year-p-8cc77482f505).
  Reinforcement learning selects histories for LLM user simulation and cold-item data augmentation.

- <a id="category-p-fc5542bf9031"></a>(CIKM 2025) **[PAnDA: Combating Negative Augmentation via Large Language Models for User Cold-Start Recommendations](https://doi.org/10.1145/3746252.3761080)**. [Year view](#year-p-fc5542bf9031).
  Preference-aligned generation and downstream-model-aware adaptation suppress harmful cold-user augmentation.

- <a id="category-p-a13bb465e974"></a>(WSDM 2025) **[Large Language Model Simulator for Cold-Start Recommendation](https://doi.org/10.1145/3701551.3703546)**. [Code](https://github.com/ColdLLM-Team/ColdLLM-repo). [Year view](#year-p-a13bb465e974).
  ColdLLM filters candidate users and simulates interactions to warm up cold-item recommendations.

- <a id="category-p-acee3d848dd9"></a>(arXiv 2025) **[FilterLLM: Text-To-Distribution LLM for Billion-Scale Cold-Start Recommendation](https://arxiv.org/abs/2502.16924)**. [Year view](#year-p-acee3d848dd9).
  A text-to-distribution LLM predicts user interaction distributions for new items at scale.

<a id="category-l-relations"></a>
##### 🚩 External Relation Supplement

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-d30c8a9e419f"></a>(arXiv 2026) **[Leveraging LLMs and Heterogeneous Knowledge Graphs for Persona-Driven Session-Based Recommendation](https://arxiv.org/abs/2604.06928)**. [Year view](#year-p-d30c8a9e419f).
  LLM personas augment heterogeneous knowledge relations for sparse session recommendation.

- <a id="category-p-cbada32414e5"></a>(arXiv 2026) **[Turning Semantics into Topology: LLM-Driven Attribute Augmentation for Collaborative Filtering](https://arxiv.org/abs/2602.21099)**. [Year view](#year-p-cbada32414e5).
  LLM attribute generation augments graph topology for sparse and cold recommendation.

- <a id="category-p-191679af8e46"></a>(WISE 2026) **[MOTIF: Motivation-guided Topology Inference for Cold-start Multimodal Recommendation](https://arxiv.org/abs/2608.25381)**. *Accepted, author-reported*. [Year view](#year-p-191679af8e46).
  LLMs extract motivations to reconstruct item relations.

- <a id="category-p-a29a5c7810ad"></a>(arXiv 2025) **[TAG-HGT: A Scalable and Cost-Effective Framework for Inductive Cold-Start Academic Recommendation](https://arxiv.org/abs/2601.02381)**. [Year view](#year-p-a29a5c7810ad).
  Offline language semantics and heterogeneous graph contrastive refinement support inductive new-scholar recommendation.

- <a id="category-p-46e2fa1f342a"></a>(KDD 2025) **[A Scalable and Efficient Signal Integration System for Job Matching](https://doi.org/10.1145/3711896.3737185)**. [arXiv](https://arxiv.org/abs/2507.09797). [Year view](#year-p-46e2fa1f342a).
  Language and graph representations mitigate cold-start job matching at industrial scale.

- <a id="category-p-c8ee960a2bdb"></a>(arXiv 2025) **[Adaptive Candidate Retrieval with Dynamic Knowledge Graph Construction for Cold-Start Recommendation](https://arxiv.org/abs/2505.20773)**. [Year view](#year-p-c8ee960a2bdb).
  Dynamic metadata-derived knowledge graphs support LLM multi-hop cold-item retrieval.

- <a id="category-p-b946899d49fe"></a>(AAAI 2025) **[Feature-Structure Adaptive Completion Graph Neural Network for Cold-start Recommendation](https://doi.org/10.1609/aaai.v39i11.33309)**. [Year view](#year-p-b946899d49fe).
  LLM-assisted feature completion and three-channel graph completion address missing cold-node features and edges.

- <a id="category-p-9a0bb97efdfc"></a>(LoG 2025) **[Tuning-Free LLM Can Build A Strong Recommender Under Sparse Connectivity And Knowledge Gap Via Extracting Intent](https://arxiv.org/abs/2505.10900)**. *Accepted, author-reported*. [Year view](#year-p-9a0bb97efdfc).
  Offline LLM intent extraction adds graph connections for cold and long-tail entities.

- <a id="category-p-285bf0a9be3c"></a>(ECIR 2025) **[LLM is Knowledge Graph Reasoner: LLM’s Intuition-aware Knowledge Graph Reasoning for Cold-start Sequential Recommendation](https://doi.org/10.1007/978-3-031-88711-6_17)**. [arXiv](https://arxiv.org/abs/2412.12464). [Year view](#year-p-285bf0a9be3c).

- <a id="category-p-961f3cccbce5"></a>(SIGIR 2025) **[Comprehending Knowledge Graphs with Large Language Models for Recommender Systems](https://arxiv.org/pdf/2410.12229)**. [arXiv](https://arxiv.org/abs/2410.12229). [Year view](#year-p-961f3cccbce5).

- <a id="category-p-af6a8e7ba5ad"></a>(WWW 2024) **[Large Language Models as Data Augmenters for Cold-Start Item Recommendation](https://doi.org/10.1145/3589335.3651532)**. [Year view](#year-p-af6a8e7ba5ad).

- <a id="category-p-e6aebf10797c"></a>(DASFAA 2024) **[Common Sense Enhanced Knowledge-based Recommendation with Large Language Model](https://arxiv.org/pdf/2403.18325)**. [arXiv](https://arxiv.org/abs/2403.18325). [Year view](#year-p-e6aebf10797c).

<a id="category-l-agent"></a>
##### 🚩 Agentic Recommendation and User Simulation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-d0675422ec7a"></a>(RecSys 2026) **[Bootstrapping Conversational Recommendation Agents At Spotify: Synthetic Data Generation and Self-Improvement Loops](https://doi.org/10.1145/3773078.3831910)**. [arXiv](https://arxiv.org/abs/2609.30297). [Year view](#year-p-d0675422ec7a).
  Bootstraps conversational music recommendation agents from synthetic interactions.

- <a id="category-p-01e8346fe478"></a>(arXiv 2026) **[PaperFlow: Profiling, Recommending, and Adapting Across Daily Paper Streams](https://arxiv.org/abs/2606.07454)**. [Year view](#year-p-01e8346fe478).
  Adaptive paper recommendation agent evaluated with simulated users and cold-start profiles.

- <a id="category-p-8e989b1635e5"></a>(arXiv 2026) **[Agent4POI: Agentic Context-Conditioned Affordance Reasoning for Multimodal Point-of-Interest Recommendation](https://arxiv.org/abs/2605.15203)**. [Year view](#year-p-8e989b1635e5).
  Agent-based contextual affordance reasoning for cold POIs.

- <a id="category-p-43392f1b18c2"></a>(arXiv 2026) **[Breaking User-Centric Agency: A Tri-Party Framework for Agent-Based Recommendation](https://arxiv.org/abs/2603.10673)**. [Code](https://github.com/Marfekey/TriRec). [Year view](#year-p-43392f1b18c2). **Related context**.
  User, item, and platform agents coordinate recommendation; exposure of new items is a motivation.

- <a id="category-p-38f5fd4e8d42"></a>(arXiv 2026) **[ChainRec: An Agentic Recommender Learning to Route Tool Chains for Diverse and Evolving Interests](https://arxiv.org/abs/2602.10490)**. [Year view](#year-p-38f5fd4e8d42).
  Tool-chain selection for agentic recommendation includes cold-start evaluation.

- <a id="category-p-45e5bf3f8925"></a>(CIKM Workshop 2026) **[SCOUT: Supply-Aware Cold-Start Proactive Query Suggestion for Travel Search](https://arxiv.org/abs/2610.05619)**. *Accepted, author-reported*. [Year view](#year-p-45e5bf3f8925). **Related context**.
  Bootstraps a proactive travel-query agent without query logs; system-level recommendation cold start.

- <a id="category-p-60fc9aed912f"></a>(arXiv 2025) **[iAgent: LLM Agent as a Shield between User and Recommender Systems](https://arxiv.org/abs/2502.14662)**. [Year view](#year-p-60fc9aed912f). **Related context**.
  User-side agents protect user interests and support less-active users; not presented as a dedicated strict cold-start benchmark.

- <a id="category-p-e9edde4a6db6"></a>(CIKM Workshop 2025) **[MARC: Multimodal and Multi-Task Agentic Retrieval-Augmented Generation for Cold-Start Recommender System](https://arxiv.org/abs/2511.08181)**. *Accepted, author-reported*. [Code](https://github.com/diddbwls/cocktail_rec_agentrag). [Year view](#year-p-e9edde4a6db6).
  Graph-grounded multimodal agentic RAG supports cold-start cocktail queries.

- <a id="category-p-2d2f3f943fcb"></a>(NeurIPS 2025) **[AgentRecBench: Benchmarking LLM Agent-based Personalized Recommender Systems](https://doi.org/10.52202/085713-5156)**. [arXiv](https://arxiv.org/abs/2505.19623). [Year view](#year-p-2d2f3f943fcb).
  Agent simulator and benchmark include an explicit cold-start recommendation scenario.

- <a id="category-p-1307a883abdf"></a>(TOIS 2025) **[User Behavior Simulation with Large Language Model-based Agents](https://doi.org/10.1145/3708985)**. [arXiv](https://arxiv.org/abs/2306.02552). [Year view](#year-p-1307a883abdf). **Related context**.
  RecAgent simulates users and social interactions; related evaluation infrastructure rather than a demonstrated strict cold-start model.

- <a id="category-p-6db1f8582172"></a>(SIGIR 2024) **[On Generative Agents in Recommendation](https://doi.org/10.1145/3626772.3657844)**. [arXiv](https://arxiv.org/abs/2310.10108). [Code](https://github.com/LehengTHU/Agent4Rec). [Year view](#year-p-6db1f8582172). **Related context**.
  Agent4Rec studies fidelity of simulated users initialized from real histories; not itself a strict cold-start recommendation solution.

### Broader Personalization

#### Cold or Sparse User Adaptation

<a id="category-p-elicit"></a>
##### 🚩 Preference Elicitation and Interactive Adaptation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-bb0a908e365a"></a>(arXiv 2026) **[Online LLM Personalization from Pairwise Preferences Across Users](https://arxiv.org/abs/2610.17203)**. [Code](https://github.com/RoGy-Labs/tutorduel-code). [Year view](#year-p-bb0a908e365a). **Personalization extension**.
  Contextual dueling bandits start without preference data and share learned priors across new users.

- <a id="category-p-cff651d1c5f8"></a>(arXiv 2026) **[Cold-Start Personalization via Bayesian Adaptive Questioning](https://arxiv.org/abs/2602.15012)**. [Year view](#year-p-cff651d1c5f8). **Personalization extension**.
  Bayesian adaptive questions infer new-user preferences without prior history.

- <a id="category-p-8eaa67b0607c"></a>(ACL Industry 2026) **[IceBreaker for Conversational Agents: Breaking the First-Message Barrier with Personalized Starters](https://arxiv.org/abs/2604.18375)**. *Accepted, author-reported*. [Year view](#year-p-8eaa67b0607c). **Related context**. **Personalization extension**.
  Initiates personalized conversations from existing user history; conversational context cold start, not zero-history users.

- <a id="category-p-8717dbb906c2"></a>(ICML 2026) **[T-POP: Test-Time Personalization with Online Preference Feedback](https://arxiv.org/abs/2509.24696)**. *Accepted, author-reported*. [Year view](#year-p-8717dbb906c2). **Personalization extension**.
  Online pairwise feedback and dueling bandits personalize frozen-model decoding for new users.

- <a id="category-p-f47426757259"></a>(NeurIPS 2025) **[Teaching Language Models to Evolve with Users: Dynamic Profile Modeling for Personalized Alignment](https://arxiv.org/abs/2505.15456)**. *Accepted, author-reported*. [Year view](#year-p-f47426757259). **Personalization extension**.
  Reinforcement learning refines user profiles interactively to address initial cold start.

<a id="category-p-adapt"></a>
##### 🚩 Few-Shot Model and Reward Adaptation

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-276fe8d04bcf"></a>(EMNLP Findings 2026) **[GMTRouter: Personalized LLM Router over Multi-turn User Interactions](https://arxiv.org/abs/2511.08590)**. [Code](https://github.com/ulab-uiuc/GMTRouter). [Year view](#year-p-276fe8d04bcf). **Personalization extension**.
  Inductive multi-turn preference graphs enable few-shot LLM routing for new users.

- <a id="category-p-0f03675c8047"></a>(arXiv 2026) **[Learning to Adapt Cross-Domain Preferences via Meta-LoRA for LLM Personalization](https://arxiv.org/abs/2608.12389)**. [Year view](#year-p-0f03675c8047). **Personalization extension**.
  Meta-learned LoRA transfers preferences to sparsely observed users across domains.

- <a id="category-p-0c396396f75e"></a>(ACL 2026) **[PRISP: Privacy-Safe Few-Shot Personalization via Lightweight Adaptation](https://doi.org/10.18653/v1/2026.acl-long.1146)**. [arXiv](https://arxiv.org/abs/2601.06471). [Year view](#year-p-0c396396f75e). **Personalization extension**.
  Task-aware LoRA anchors adapt to a few private user examples without sharing user-specific parameters.

- <a id="category-p-9c312e7b36bf"></a>(COLM 2026) **[Uncertainty-Aware Variational Reward Factorization via Probabilistic Preference Bases for LLM Personalization](https://arxiv.org/abs/2604.00997)**. *Accepted, author-reported*. [Code](https://github.com/Gyu-Seok-Lee/VRF_COLM26). [Year view](#year-p-9c312e7b36bf). **Personalization extension**.
  Variational preference distributions and probabilistic reward bases generalize under scarce feedback and unseen users.

- <a id="category-p-fb013bb2da30"></a>(arXiv 2026) **[Synthetic Interaction Data for Scalable Personalization in Large Language Models](https://arxiv.org/abs/2602.12394)**. [Year view](#year-p-fb013bb2da30). **Related context**. **Personalization extension**.
  Synthetic personalized interactions improve prompt optimization under sparse preference signals; not a strict zero-history claim.

- <a id="category-p-e02dc1c90e31"></a>(ICLR 2026) **[P-GenRM: Personalized Generative Reward Model with Test-time User-based Scaling](https://arxiv.org/abs/2602.12116)**. *Accepted, author-reported*. [Year view](#year-p-e02dc1c90e31). **Personalization extension**.
  Personalized generative reward chains use prototype transfer to generalize to new users with limited feedback.

- <a id="category-p-ce3013554c4e"></a>(SIGIR 2026) **[One Adapts to Any: Meta Reward Modeling for Personalized LLM Alignment](https://arxiv.org/abs/2601.18731)**. *Accepted, author-reported*. [Code](https://github.com/ModalityDance/MRM). [Year view](#year-p-ce3013554c4e). **Personalization extension**.
  Meta-learned reward-mixture weights adapt to unseen users from a few preferences.

- <a id="category-p-6cd93d469ecf"></a>(ICLR 2026) **[PreferThinker: Reasoning-based Personalized Image Preference Assessment](https://arxiv.org/abs/2511.00609)**. *Accepted, author-reported*. [Year view](#year-p-6cd93d469ecf). **Personalization extension**.
  Predicts user preference profiles from a small reference-image set for personalized assessment.

- <a id="category-p-056e7f876e69"></a>(ICLR 2026) **[FSPO: Few-Shot Optimization of Synthetic Preferences Effectively Personalizes to Real Users](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2118ec72f6396c7e7bb2407e2d05eb4-Abstract-Conference.html)**. [Year view](#year-p-056e7f876e69). **Personalization extension**.
  Meta-learned reward functions infer personal preferences from a few examples; synthetic preferences are tested on real users.

- <a id="category-p-42a7927c711f"></a>(arXiv 2025) **[MTA: A Merge-then-Adapt Framework for Personalized Large Language Model](https://arxiv.org/abs/2511.20072)**. [Year view](#year-p-42a7927c711f). **Personalization extension**.
  Shared meta-LoRAs and lightweight stacking support few-shot user personalization.

- <a id="category-p-f8c78c9713ce"></a>(arXiv 2025) **[PersonalizedRouter: Personalized LLM Routing via Graph-based User Preference Modeling](https://arxiv.org/abs/2511.16883)**. [Year view](#year-p-f8c78c9713ce). **Personalization extension**.
  Heterogeneous preference graphs adapt LLM routing to new users and models.

- <a id="category-p-ebcee5ab04ea"></a>(arXiv 2025) **[LoRe: Personalizing LLMs via Low-Rank Reward Modeling](https://arxiv.org/abs/2504.14439)**. [Year view](#year-p-ebcee5ab04ea). **Personalization extension**.
  Low-rank reward functions provide few-shot adaptation to unseen users.

<a id="category-p-memory"></a>
##### 🚩 Profiles and Memory Transfer

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-2610de18f291"></a>(arXiv 2026) **[ZIPP:Zero-shot Image Personalization from Personas](https://arxiv.org/abs/2606.08841)**. [Year view](#year-p-2610de18f291). **Personalization extension**.
  Zero-shot persona conditioning personalizes image generation without user-specific training.

- <a id="category-p-e952e2a95537"></a>(arXiv 2026) **[Sparse Personalized Text Generation with Multi-Trajectory Reasoning](https://arxiv.org/abs/2604.24996)**. [Year view](#year-p-e952e2a95537). **Personalization extension**.
  Multiple reasoning trajectories exploit sparse personal contexts for personalized text generation.

- <a id="category-p-4340ace2b9f3"></a>(arXiv 2026) **[Reasoning-Based Personalized Generation for Users with Sparse Data](https://arxiv.org/abs/2602.21219)**. [Year view](#year-p-4340ace2b9f3). **Personalization extension**.
  Graph-structured sparse user context supports personalized generation.

- <a id="category-p-683ede13f000"></a>(ICLR 2026) **[Learning to summarize user information for personalized reinforcement learning from human feedback](https://arxiv.org/abs/2507.13579)**. [Year view](#year-p-683ede13f000). **Personalization extension**.
  Learned summaries generalize personalized reward modeling to new users and topics.

- <a id="category-p-295a8ecf3cb5"></a>(arXiv 2025) **[Towards Proactive Personalization through Profile Customization for Individual Users in Dialogues](https://arxiv.org/abs/2512.15302)**. [Year view](#year-p-295a8ecf3cb5). **Personalization extension**.
  Sequential profile inference addresses initial user cold start in dialogue.

- <a id="category-p-93d3633fe1fd"></a>(arXiv 2025) **[From Personal to Collective: On the Role of Local and Global Memory in LLM Personalization](https://arxiv.org/abs/2509.23767)**. [Year view](#year-p-93d3633fe1fd). **Personalization extension**.
  Local and collective memory supply information for users with little history.

- <a id="category-p-74a64fe8ffc4"></a>(arXiv 2025) **[HyPerAlign: Interpretable Personalized LLM Alignment via Hypothesis Generation](https://arxiv.org/abs/2505.00038)**. [Year view](#year-p-74a64fe8ffc4). **Personalization extension**.
  Hypotheses inferred from a few writing examples enable sample-efficient personalization.

<a id="category-p-benchmark"></a>
##### 🚩 Personalization Benchmarks

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-3bb9f9964504"></a>(arXiv 2025) **[PrefDisco: Benchmarking Proactive Personalized Reasoning](https://arxiv.org/abs/2510.00177)**. [Year view](#year-p-3bb9f9964504). **Personalization extension**.
  Tests proactive preference elicitation and reasoning with no prior user history.

- <a id="category-p-4c71b3d9c076"></a>(COLM 2025) **[CUPID: Evaluating Personalized and Contextualized Alignment of LLMs from Interactions](https://arxiv.org/abs/2508.01674)**. *Accepted, author-reported*. [Year view](#year-p-4c71b3d9c076). **Related context**. **Personalization extension**.
  Context-dependent preference inference from interaction histories; contextual transfer rather than strict cold-start evaluation.

### Evaluation and Resources

#### Protocols and Deployment

<a id="category-e-eval"></a>
##### 🚩 Benchmarks, Diagnostics, Datasets, and Deployment Audits

[Contents](#contents) · [Taxonomy](#taxonomy-tree)

- <a id="category-p-8bed52fbe9d2"></a>(RecSys 2026) **[Predicting Custom-Feed Returns for New Bluesky Posts: A Prospective Study](https://doi.org/10.1145/3773078.3841263)**. [arXiv](https://arxiv.org/abs/2608.13874). [Year view](#year-p-8bed52fbe9d2).
  Evaluates routing newly published posts to customized feeds.

- <a id="category-p-4bf6577d383d"></a>(arXiv 2026) **[Can Generative Recommendation Reach Cold Items? A Temporal Perspective on Semantic-ID Generation](https://arxiv.org/abs/2607.21101)**. [Year view](#year-p-4bf6577d383d).
  Tests whether semantic-ID generative retrieval can reach temporally held-out cold items.

- <a id="category-p-499fd6b0e0f1"></a>(SIGIR 2026) **[SplitLight: An Exploratory Toolkit for Recommender Systems Datasets and Splits](https://doi.org/10.1145/3805712.3808631)**. [arXiv](https://arxiv.org/abs/2602.19339). [Year view](#year-p-499fd6b0e0f1).
  Toolkit explicitly supports and diagnoses cold-start dataset splits.

- <a id="category-p-c22796b15d68"></a>(arXiv 2026) **[Diagnosing and Mitigating Retrieval Bottlenecks in LLM-Based Cold-Start Recommendation](https://arxiv.org/abs/2606.29947)**. [Year view](#year-p-c22796b15d68).
  Diagnoses retrieval bottlenecks and fusion in LLM-based cold-start ranking.

- <a id="category-p-80297ca33147"></a>(arXiv 2026) **[Jump Start or False Start? A Theoretical and Empirical Evaluation of LLM-initialized Bandits](https://arxiv.org/abs/2604.02527)**. [Year view](#year-p-80297ca33147).
  Audits misalignment of LLM-generated preference priors in cold-start bandits.

- <a id="category-p-afc1a25cb6e9"></a>(arXiv 2026) **[Cold-Starts in Generative Recommendation: A Reproducibility Study](https://arxiv.org/abs/2603.29845)**. [Year view](#year-p-afc1a25cb6e9).
  Reproducibility study of generative recommendation under cold-start protocols.

- <a id="category-p-4181eb5fd1e4"></a>(arXiv 2026) **[Diagnosing LLM-based Rerankers in Cold-Start Recommender Systems: Coverage, Exposure and Practical Mitigations](https://arxiv.org/abs/2604.16318)**. [Code](https://github.com/nikita-zmanovskiy/cold-start-algorithm). [Year view](#year-p-4181eb5fd1e4).
  Audits candidate coverage and exposure in LLM cold-start reranking.

- <a id="category-p-872fc9ee0cdb"></a>(ICAIF Workshop (MFMB, non-archival) 2026) **[INTENT: Out-of-Sample, Out-of-Time, and Cold-Start Evaluation on User Event Sequences](https://arxiv.org/abs/2611.13069)**. *Accepted, author-reported*. [Code](https://github.com/kthaisociety/intent). [Year view](#year-p-872fc9ee0cdb).
  Temporal and entity holdouts on user event sequences.

- <a id="category-p-3c7f931551f9"></a>(WWW 2026) **[VK-LSVD: A Large-Scale Industrial Dataset for Short-Video Recommendation](https://arxiv.org/abs/2602.04567)**. *Accepted, author-reported*. [Year view](#year-p-3c7f931551f9). **Related context**.
  Large-scale video data enable cold-start evaluation; dataset rather than a cold-start model.

- <a id="category-p-e424e294d411"></a>(arXiv 2025) **[Do Reviews Matter for Recommendations in the Era of Large Language Models?](https://arxiv.org/abs/2512.12978)**. [Code](https://github.com/zhytk/RAREval-data-processing). [Year view](#year-p-e424e294d411).
  Evaluates review removal and distortion under sparse and cold-user conditions.

- <a id="category-p-081f69b935c8"></a>(arXiv 2025) **[Are Large Language Models Really Effective for Training-Free Cold-Start Recommendation?](https://arxiv.org/abs/2512.13001)**. [Year view](#year-p-081f69b935c8).
  Controlled comparison of text embeddings and LLM reranking with no user interactions or task-specific training.

- <a id="category-p-8c2d62bd0510"></a>(RecSys 2025) **[On Inherited Popularity Bias in Cold-Start Item Recommendation](https://doi.org/10.1145/3705328.3748035)**. [arXiv](https://arxiv.org/abs/2510.11402). [Year view](#year-p-8c2d62bd0510).
  Measures inherited popularity bias in cold-item recommenders and proposes mitigation.

- <a id="category-p-291e31b6fdd8"></a>(RecSys 2025) **[Recommendation Is a Dish Better Served Warm](https://doi.org/10.1145/3705328.3759331)**. [arXiv](https://arxiv.org/abs/2508.07856). [Year view](#year-p-291e31b6fdd8).
  Systematically varies interaction thresholds to examine the cold/warm boundary.

- <a id="category-p-ad7fd652e4e4"></a>(RecSys Workshop 2025) **[Revealing Potential Biases in LLM-Based Recommender Systems in the Cold Start Setting](https://arxiv.org/abs/2508.20401)**. *Accepted, author-reported*. [Year view](#year-p-ad7fd652e4e4).
  Audits demographic and language biases under zero-context recommendation.

- <a id="category-p-98b6cc031928"></a>(RecSys 2025) **[Privacy Risks of LLM-Empowered Recommender Systems: An Inversion Attack Perspective](https://arxiv.org/abs/2508.03703)**. *Accepted, author-reported*. [Year view](#year-p-98b6cc031928). **Related context**.
  Privacy audit of LLM recommenders; a deployment concern, not a cold-start method.

- <a id="category-p-60f30cbf07ce"></a>(RecSys 2025) **[Revisiting Prompt Engineering: A Comprehensive Evaluation for LLM-based Personalized Recommendation](https://arxiv.org/abs/2507.13525)**. *Accepted, author-reported*. [Year view](#year-p-60f30cbf07ce).
  Single-user training-free recommendation compares prompts, accuracy, and inference cost.

- <a id="category-p-4cdfbd58926e"></a>(SIGIR 2021) **[Fairness among New Items in Cold Start Recommender Systems](https://doi.org/10.1145/3404835.3462948)**. [Code](https://github.com/Zziwei/Fairness-in-Cold-Start-Recommendation). [Year view](#year-p-4cdfbd58926e).

## Survey Papers

| **Paper Title** | **Venue** | **Paper Link** | **Resource Link** |
| --------------- | :--------: | :--------: | :--------: | 
| 🌟 Cold-Start Recommendation towards the Era of Large Language Models (LLMs): A Comprehensive Survey and Roadmap | Arxiv 2025 | [[Paper]](https://arxiv.org/pdf/2501.01945) | This repository | 
| User Cold Start Problem in Recommendation Systems: A Systematic Review | IEEE Access 2023 | [[Paper]](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10339320) | N/A |  
| Approaches and algorithms to mitigate cold start problems in recommender systems: a systematic literature review | JIIS 2022 | [[Paper]](https://link.springer.com/article/10.1007/s10844-022-00698-5) | N/A |
| Eliciting Auxiliary Information for Cold Start User Recommendation: A Survey | Applied Sciences 2021 | [[Paper]](https://www.mdpi.com/2076-3417/11/20/9608/pdf) | N/A |
| Cold Start in Recommender Systems—A Survey from Domain Perspective | ICDTIT 2020 | [[Paper]](https://link.springer.com/chapter/10.1007/978-981-15-9509-7_19) | N/A |
| Social network data to alleviate cold-start in recommender system: A systematic review | IPM 2018 | [[Paper]](https://www.sciencedirect.com/science/article/pii/S0306457317306544) | N/A |
| A Survey on Solving Cold Start Problem in Recommender Systems | ICCCA 2017 | [[Paper]](https://www.researchgate.net/profile/Jyotirmoy-Gope-2/publication/322001810_A_survey_on_solving_cold_start_problem_in_recommender_systems/links/5f9ae635a6fdccfd7b8846b0/A-survey-on-solving-cold-start-problem-in-recommender-systems.pdf) | N/A |

---

## Open-Source Toolkit

🤖 **ColdRec: An Open-Source Benchmark Toolbox for Cold-Start Recommendation** [[Github]](https://github.com/YuanchenBei/ColdRec)

---

## Citation
```
@article{zhang2025cold,
  title={Cold-Start Recommendation towards the Era of Large Language Models (LLMs): A Comprehensive Survey and Roadmap},
  author={Zhang, Weizhi and Bei, Yuanchen and Yang, Liangwei and Zou, Henry Peng and Zhou, Peilin and Liu, Aiwei and Li, Yinghui and Chen, Hao and Wang, Jianling and Wang, Yu and others},
  journal={arXiv preprint arXiv:2501.01945},
  year={2025}
}
```
