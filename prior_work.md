# Prior Work: Representational Geometry and In-Context Few-Shot Categorization in LLMs

This document collects prior work for a project asking a specific question. Sorscher, Ganguli & Sompolinsky (PNAS 2022) give a closed-form theory of few-shot prototype learning, built from four geometric quantities of concept manifolds (signal, bias, dimension, signal-noise overlap) that combine into an SNR and an error `H(SNR)`. If we compute that theory on an LLM's own hidden representations of concept words, does it predict the LLM's actual in-context few-shot categorization accuracy? The prompts look like `dog -> A, cat -> A, tree -> B, ... bat -> ?`.

The search used arXiv, Semantic Scholar (including the citation list of Sorscher et al. 2022 and of the closest hits), OpenReview/NeurIPS listings, PMC and general web search. It was done on 2026-10-15.

**How to read the verification tags:**
- **[verified]**: I opened the arXiv, PMC, ACL Anthology or conference abstract page and checked the title, authors and content.
- **[verified-listing]**: the paper and its URL appeared in search results or index listings with a consistent title, authors and arXiv ID, but I did not open the abstract page myself.
- **[partially verified]**: I could not read the full text, so some details are uncertain. The note says which.

---

## 1. The Sorscher et al. theory and its direct follow-ups

- **Sorscher, Ganguli & Sompolinsky (2022). "Neural representational geometry underlies few-shot concept learning." *PNAS* 119(43): e2200800119.** [verified]
  - URLs: https://www.pnas.org/doi/10.1073/pnas.2200800119 and https://pmc.ncbi.nlm.nih.gov/articles/PMC9618072
  - Preprint: "The Geometry of Concept Learning," bioRxiv 10.1101/2021.03.21.436284 (https://www.biorxiv.org/content/biorxiv/early/2021/05/16/2021.03.21.436284.full.pdf). There is no arXiv version; the "arXiv 2103.xxxx" guess in the project notes is wrong, and the preprint is on bioRxiv.
  - This is the core theory. A plastic linear readout using a prototype (class-mean) rule learns novel concepts from m examples. Its error is a Gaussian tail function of a geometric SNR built from the signal (centroid separation), bias (radius asymmetry), effective dimension, and signal-noise and noise-noise overlaps.
  - The authors validate it on macaque IT data and on DNN (vision) representations. They also include zero-shot learning from language-derived prototypes, using word embeddings as prototypes for visual manifolds. That is the only place language enters the paper.

- **Li, Sorscher & Sompolinsky (2024). "Representations and generalization in artificial and brain neural networks." *PNAS* 121(27): e2311805121 (Perspective).** [verified]
  - URLs: https://www.pnas.org/doi/10.1073/pnas.2311805121 and https://pmc.ncbi.nlm.nih.gov/articles/PMC11228472/
  - This review restates the few-shot prototype theory, with error = H(SNR), alongside manifold capacity theory. It frames manifold geometry as the link between representation and generalization.
  - It mentions LLMs only in passing and does not discuss in-context learning.

- **Schrage, Irie & Sompolinsky (2024). "Neural Representational Geometry of Concepts in Large Language Models." NeurIPS 2024 Workshop on Symmetry and Geometry in Neural Representations (NeurReps), poster.** [partially verified]
  - URLs: https://neurips.cc/virtual/2024/101472, https://openreview.net/forum?id=15DaXpHhiW and https://mlanthology.org/neuripsw/2024/schrage2024neuripsw-neural
  - **This is the closest prior work on the "theory on LLM representations" side.** It applies the Sorscher et al. (2022) few-shot geometry theory to concept-category embeddings from multiple layers of LLaMA-3-8B, and also to OpenAI text-embedding-3-large. It reports layer-dependent geometric properties that appear specific to language models.
  - The abstract describes few-shot classification by a prototype readout on embeddings. It does **not** mention measuring the LLM's own in-context learning behavior.
  - I could not read the full text because OpenReview blocked access with a bot check. Whether any ICL comparison appears in the body is therefore unconfirmed, though the abstract gives no indication of one.

- **St-Yves, Kay & Naselaris (2025). "Variation in the geometry of concept manifolds across human visual cortex." *PLoS Computational Biology* 21(9): e1013416.** [verified]
  - URLs: https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013416 and https://pmc.ncbi.nlm.nih.gov/articles/PMC12445742/ (bioRxiv 2024.11.26.625280)
  - Applies the Sorscher SNR decomposition to 7T fMRI concept manifolds from the Natural Scenes Dataset and to DNN layers.
  - In cortex, accuracy gains are driven by signal, while dimension tends to fall. In DNNs, early-layer gains come from dimension.
  - It is a template for using the signal/dimension/overlap decomposition to explain *why* accuracy differs between representations.

- **Avidan, Lee & Sompolinsky (2026). "Sparse Prototype Code Underlies Classification and Prediction Across Modalities." arXiv:2608.15632.** [verified]
  - URL: https://arxiv.org/abs/2608.15632
  - Builds a mean-field theory of classification from centroid-structured within-class variability, meaning variability along the true-class and rival-class centroid directions plus a radius rescaling for non-Gaussian statistics.
  - It predicts accuracy across vision, audio and *language* models, and the relevant quantities improve with scale. It is a recent extension of the Sorscher-style theory, including to language models.
  - It does not address in-context learning, based on the abstract.

## 2. Manifold and representational geometry of language models

- **Chung, Lee & Sompolinsky (2018). "Classification and Geometry of General Perceptual Manifolds." *Physical Review X* 8, 031003.** arXiv:1710.06487. [verified-listing]
  - URL: https://arxiv.org/abs/1710.06487
  - Introduces manifold capacity theory and the geometric manifold radius and dimension. This is the sister theory to Sorscher et al.: it covers full-data linear separability rather than few-shot prototype error.

- **Cohen, Chung, Lee & Sompolinsky (2020). "Separability and geometry of object manifolds in deep neural networks." *Nature Communications* 11: 746.** [verified-listing]
  - URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7005295/
  - Shows that capacity rises across DNN layers through reductions in manifold radius, dimension and inter-manifold correlations. It is the standard reference for layer-wise manifold geometry in vision networks.

- **Mamou, Le, Del Rio, Stephenson, Tang, Kim & Chung (2020). "Emergence of Separable Manifolds in Deep Language Representations." ICML 2020.** arXiv:2006.01095. [verified-listing]
  - URL: https://arxiv.org/abs/2006.01095
  - The first application of mean-field manifold capacity to transformer language models (BERT and others), using word, POS and other linguistic-category manifolds.
  - Masked-token manifolds become more separable with depth, while contextualized word manifolds lose capacity. It is the direct precursor for measuring concept-manifold geometry in LMs.

- **Park, Choe & Veitch (2024). "The Linear Representation Hypothesis and the Geometry of Large Language Models." ICML 2024.** arXiv:2311.03658. [verified-listing]
  - URL: https://arxiv.org/abs/2311.03658
  - Formalizes linear concept representations and proposes a "causal inner product" for measuring geometry in LLaMA-2.
  - Relevant to choosing the metric when computing signal and overlap terms on LLM hidden states.

- **Park, Choe, Jiang & Veitch (2025). "The Geometry of Categorical and Hierarchical Concepts in Large Language Models." ICLR 2025.** arXiv:2406.01506. [verified-listing]
  - URL: https://arxiv.org/abs/2406.01506
  - Categorical concepts (for example, animal vs. plant from WordNet) are represented as simplices or polytopes, and hierarchically related concepts are orthogonal, in Gemma and LLaMA-3.
  - It directly concerns the geometry of concept-word categories that our A/B prompts would draw on.

- **Valeriani, Doimo, Cuturello, Laio, Ansuini & Cazzaniga (2023). "The geometry of hidden representations of large transformer models." NeurIPS 2023.** arXiv:2302.00294. [verified-listing]
  - URL: https://ar5iv.labs.arxiv.org/html/2302.00294
  - Intrinsic-dimension profiles across layers: the ID expands, then contracts, and the ID minimum marks semantically rich layers.
  - Note that the models are protein language models and image transformers, not text LLMs. It is useful as a layer-selection heuristic.

- **Cheng, Doimo, Kervadec, Macocco, Yu, Laio & Baroni (2025). "Emergence of a High-Dimensional Abstraction Phase in Language Transformers." ICLR 2025.** arXiv:2405.15471. [verified-listing]
  - URL: https://arxiv.org/abs/2405.15471
  - Text LMs show an intermediate-layer peak in intrinsic dimension that marks the first full linguistic abstraction. Representations in this phase transfer best to downstream tasks, and an earlier onset predicts better LM performance.
  - Suggests which layers to probe for concept geometry.

- **Ansuini, Laio, Macke & Zoccolan (2019). "Intrinsic dimension of data representations in deep neural networks." NeurIPS 2019.** arXiv:1905.12784. [verified-listing]
  - URL: https://arxiv.org/abs/1905.12784
  - The foundational ID-across-layers paper. Last-layer ID tracks test accuracy in vision networks.

- **Tulchinskii, Kuznetsov, Kushnareva, Cherniavskii, Barannikov, Piontkovskaya, Nikolenko & Burnaev (2023). "Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts." NeurIPS 2023.** arXiv:2306.04723. [verified-listing]
  - URL: https://arxiv.org/abs/2306.04723
  - An example of intrinsic dimension of text-embedding manifolds as a measurable, behaviorally meaningful quantity. It is peripheral to our question.

- **Li, Michaud, Baek, Engels, Sun & Tegmark (2025). "The Geometry of Concepts: Sparse Autoencoder Feature Structure." *Entropy* 27(4): 344.** arXiv:2410.19750. [verified-listing]
  - URL: https://arxiv.org/abs/2410.19750
  - Multi-scale geometry of LLM SAE features: analogy "crystals", semantic "lobes", and power-law eigenvalue spectra that are steepest in middle layers.
  - Relevant to the anisotropy and dimension of concept manifolds.

- **Shani, Soffer, Jurafsky, LeCun & Shwartz-Ziv (2025/2026). "From Tokens to Thoughts: How LLMs and Humans Trade Compression for Meaning." ICLR 2026.** arXiv:2505.17117. [verified-listing]
  - URL: https://arxiv.org/abs/2505.17117
  - Compares the category structure of 40+ LLMs' embeddings to human categorization benchmarks (Rosch; McCloskey & Glucksberg).
  - LLM clusters match broad human categories but miss typicality structure and compress more aggressively.
  - It also cites Sorscher et al. 2022, according to the Semantic Scholar citation list.

- **Chun, Polo & Chung (2026). "Emergent Manifold Separability during Reasoning in Large Language Models." arXiv:2602.20338.** [verified]
  - URL: https://arxiv.org/abs/2602.20338
  - Uses manifold capacity theory to track the linear separability of concept manifolds during chain-of-thought.
  - Finds a "transient geometric pulse" that linear-probe accuracy misses. This shows that geometric theory can diverge from probing.

- **Singh & Chopra (2026). "Geometry of Human Perceptual Domains Emerges Transiently in LLM Representations." arXiv:2605.27970.** [verified]
  - URL: https://www.emergentmind.com/papers/2605.27970 (arXiv:2605.27970)
  - RSA between LLM residual-stream geometry and human perceptual spaces (color, pitch, taste, emotion). Alignment peaks in middle layers.

## 3. Mechanisms of in-context learning for classification

### Task and function vectors, label anchors
- **Hendel, Geva & Globerson (2023). "In-Context Learning Creates Task Vectors." Findings of EMNLP 2023.** arXiv:2310.15916. [verified-listing]
  - URL: https://arxiv.org/abs/2310.15916
  - ICL compresses the demonstrations into a single "task vector" at an intermediate layer, which then modulates the query's processing.
  - Implication: the ICL classifier is not necessarily a prototype rule on concept-word representations.

- **Todd, Li, Sen Sharma, Mueller, Wallace & Bau (2024). "Function Vectors in Large Language Models." ICLR 2024.** arXiv:2310.15213. [verified-listing]
  - URL: https://arxiv.org/abs/2310.15213
  - A small set of attention heads carries a compact "function vector" for the demonstrated task, found through causal mediation.

- **Wang, Li, Dai, Chen, Zhou, Meng, Zhou & Sun (2023). "Label Words are Anchors: An Information Flow Perspective for Understanding In-Context Learning." EMNLP 2023.** arXiv:2305.14160. [verified-listing]
  - URL: https://arxiv.org/abs/2305.14160
  - In shallow layers, label-word tokens aggregate information from the demonstrations; deep layers read from them.
  - Their anchor-based analysis computes a per-class aggregation over demonstrations, which is close in spirit to a learned prototype at the label position.

- **Yang, Cho, Zhong & Inoue (2025). "Unifying Attention Heads and Task Vectors via Hidden State Geometry in In-Context Learning." NeurIPS 2025.** arXiv:2505.18752. [verified]
  - URL: https://arxiv.org/abs/2505.18752
  - Explains ICL classification accuracy through two geometric properties of query hidden states: *separability*, which emerges in early layers via previous-token heads, and *alignment* with the label unembeddings, which emerges in later layers via induction heads and task vectors.
  - A key reference: geometry predicts ICL, but it is measured on in-prompt hidden states, not on the Sorscher SNR.

### ICL as an implicit learner (gradient descent, kernel regression, prototype)
- **von Oswald, Niklasson, Randazzo, Sacramento, Mordvintsev, Zhmoginov & Vladymyrov (2023). "Transformers learn in-context by gradient descent." ICML 2023.** arXiv:2212.07677. [verified-listing]
  - URL: https://arxiv.org/abs/2212.07677
  - Linear self-attention can implement a step of gradient descent on in-context regression data.
  - One step of GD from zero weights on a linear readout with a squared loss is closely related to a class-mean (prototype/Hebbian) readout. This matters for motivating a prototype learner as the reference model.

- **Dai, Sun, Dong, Hao, Ma, Sui & Wei (2023). "Why Can GPT Learn In-Context? Language Models Implicitly Perform Gradient Descent as Meta-Optimizers." Findings of ACL 2023.** arXiv:2212.10559. [verified-listing]
  - URL: https://arxiv.org/abs/2212.10559
  - Argues that attention has a dual form as gradient descent, and that ICL behaves like implicit fine-tuning.

- **Han, Wang, Zhao & Ji (2025). "Understanding Emergent In-Context Learning from a Kernel Regression Perspective." TMLR 2025.** arXiv:2305.12766. [verified-listing]
  - URL: https://arxiv.org/abs/2305.12766
  - In the large-demonstration limit, Bayesian ICL approaches kernel regression, and LLM attention behaves like kernel regression empirically.
  - This is an exemplar-style alternative to a prototype account.

- **Cho, Sakai, Kato, Tanaka, Ishii & Inoue (2025). "Token-based Decision Criteria Are Suboptimal in In-context Learning." NAACL 2025.** arXiv:2406.16535. [verified]
  - URL: https://arxiv.org/abs/2406.16535
  - "Hidden Calibration" replaces label-token probabilities with a nearest-centroid (prototype) classifier on last hidden states. It beats token-based ICL by 20-50%, which shows the LLM's own readout is worse than a prototype readout on its representations.
  - Directly relevant to the gap between a "theory/prototype" prediction and the LLM's behavior.

### Role of labels: random, flipped, and semantically-unrelated labels
- **Min, Lyu, Holtzman, Artetxe, Lewis, Hajishirzi & Zettlemoyer (2022). "Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?" EMNLP 2022.** arXiv:2202.12837. [verified-listing]
  - URL: https://arxiv.org/abs/2202.12837
  - Random labels barely hurt ICL on standard tasks. Demonstrations mostly convey the label space, input distribution and format.
  - A caution that LLM ICL may not "learn" the mapping at all on familiar tasks. Our arbitrary A/B design is meant to force it to.

- **Wei, Wei, Tay, Tran, Webson, Lu, Chen, Liu, Huang, Zhou & Ma (2023). "Larger language models do in-context learning differently."** arXiv:2303.03846. [verified-listing]
  - URL: https://arxiv.org/abs/2303.03846
  - The ability to follow flipped labels and semantically-unrelated labels (SUL-ICL, for example "foo/bar") emerges with scale.
  - The A/B prompt in this project is exactly a SUL-ICL setting, so model size should matter.

- **Wei, Hou, Lampinen, Chen, Huang, Tay, Chen, Lu, Zhou, Ma & Le (2023). "Symbol tuning improves in-context learning in language models."** arXiv:2305.08298. [verified-listing]
  - URL: https://arxiv.org/abs/2305.08298
  - Fine-tuning with arbitrary symbol labels improves learning of input-label mappings in context.

- **Pan, Gao, Chen & Chen (2023). "What In-Context Learning 'Learns' In-Context: Disentangling Task Recognition and Task Learning." Findings of ACL 2023.** arXiv:2305.09731. [verified-listing]
  - URL: https://arxiv.org/abs/2305.09731
  - Separates task recognition (using priors) from task learning (new input-label mappings, for example abstract labels). Task learning grows with scale and with the number of demonstrations.
  - The project's A/B design measures task learning.

- **Kossen, Gal & Rainforth (2024). "In-Context Learning Learns Label Relationships but Is Not Conventional Learning." ICLR 2024.** arXiv:2307.12375. [verified-listing]
  - URL: https://arxiv.org/abs/2307.12375
  - ICL does use in-context labels, but it struggles to override pretraining preferences and weights context unevenly. These are deviations from an ideal learner that a geometric theory might not capture.

- **Marinescu, Cho & Oermann (2025). "On the Relationship Between the Choice of Representation and In-Context Learning."** arXiv:2510.08372. [verified]
  - URL: https://arxiv.org/abs/2510.08372
  - Label-set representation sets a baseline accuracy, and additional demonstrations add learning roughly independently of it.

### Data and training origins (background)
- **Chan, Santoro, Lampinen, Wang, Singh, Richemond, McClelland & Hill (2022). "Data Distributional Properties Drive Emergent In-Context Learning in Transformers." NeurIPS 2022.** arXiv:2205.05055. [verified-listing]
  - URL: https://arxiv.org/abs/2205.05055
  - Burstiness and many rare classes drive ICL. It uses few-shot exemplar-to-label classification very similar to our setup, but on small transformers trained from scratch.

## 4. LLM in-context categorization vs. human category and concept learning

- **Binz & Schulz (2023). "Using cognitive psychology to understand GPT-3." *PNAS* 120(6): e2218523120.** arXiv:2206.14576. [verified-listing]
  - URL: https://arxiv.org/abs/2206.14576
  - The template for "machine psychology": running classic cognitive experiments on LLMs through prompting.

- **Coda-Forno, Binz, Akata, Botvinick, Wang & Schulz (2023). "Meta-in-context learning in large language models." NeurIPS 2023.** arXiv:2305.12907. [verified-listing]
  - URL: https://arxiv.org/abs/2305.12907
  - LLMs' in-context learning strategies and priors can themselves be reshaped in context.

- **Jagadish, Coda-Forno, Thalmann, Schulz & Binz (2024). "Human-like Category Learning by Injecting Ecological Priors from Large Language Models into Neural Networks." ICML 2024.** arXiv:2402.01821. [verified-listing; author list from memory and not checked on the page]
  - URL: https://arxiv.org/abs/2402.01821
  - Uses LLMs to generate ecologically valid category-learning tasks, then meta-learns a model (ERMI) that fits human category learning better than classic models.
  - It fits prototype and exemplar (GCM) models to human and model choices. The LLM here is a task generator, not the learner whose ICL is studied.

- **Wang, McCoy & Steinert-Threlkeld (2024). "Minimization of Boolean Complexity in In-Context Concept Learning."** arXiv:2412.02823. [verified]
  - URL: https://arxiv.org/abs/2412.02823
  - LLM in-context concept-learning accuracy tracks the Boolean complexity of the concept (a Feldman-style human result), which suggests a human-like simplicity bias.
  - This is an existing "predict ICL difficulty from a cognitive-science theory" study. It uses a logical/rule account rather than a representational-geometry account.

- **Bazigaran & Sohn (2025). "Concept Generalization in Humans and Large Language Models: Insights from the Number Game."** arXiv:2512.20162; NeurIPS 2025 workshop. [verified-listing]
  - URL: https://arxiv.org/abs/2512.20162
  - A Bayesian concept-learning model fits humans better than LLMs. LLMs lean on mathematical rules more than similarity and need more examples than humans to generalize.

- **Additional LLM-typicality work** surfaced in search but was not individually verified, for example "Exploring Category Structure with Contextual Language Models and Lexical Semantic Networks," arXiv:2302.06942 (https://arxiv.org/abs/2302.06942). It addresses whether LM representations show human prototype and typicality structure.

**Gap in this cluster:** I did **not** find a paper that fits prototype vs. exemplar (GCM) models directly to an LLM's own in-context categorization choices over concept words. Existing work either uses LLMs to generate tasks (Jagadish et al.), uses rule complexity (Wang et al.), or analyzes static embeddings (Shani et al.). The one exception is Xiong et al. 2026 (Section 5), which compares online learners including a prototype model.

## 5. Work directly linking representational geometry to ICL or few-shot performance

- **Xiong, Ji-An, Wilson, Lee & Wei (2026). "Large language models reorganize representational geometry during in-context learning." COLM 2026.** arXiv:2605.28854. [verified; HTML full text partially read]
  - URL: https://arxiv.org/abs/2605.28854
  - **This is the closest prior work on the "geometry predicts ICL behavior" side.**
  - The binary ICL tasks are defined by projecting the model's own sentence representations onto chosen axes: a logistic-regression probe axis or PCs, at several layers. All tasks are linearly separable, yet ICL learnability varies systematically by axis.
  - Successful ICL comes with a reorganization of final-layer geometry. The authors compute manifold SNR (citing Sorscher et al. 2022), capacity, radius and dimension.
  - Across conditions, SNR correlates with ICL accuracy (r = 0.71) and dimension even more strongly (r = -0.87).
  - Among six online learners, a **prototype (centroid) learner** in normalized representation space best fits LLM trial-by-trial responses.
  - **How it differs from this project:**
    - It uses sentence stimuli (ETHICS, SST-2, CoLA, LIAR) with axis-defined arbitrary labels in a "neurofeedback" prompt and 0/1 labels, not natural concept-word categories.
    - SNR is used as a correlational descriptor of in-context-reorganized geometry. The closed-form `H(SNR)` error prediction from pre-context concept-word geometry is not tested against ICL accuracy as a function of the number of shots m.
    - It has no explicit three-way theory vs. simulated-prototype vs. LLM comparison of the kind proposed here.

- **Kalmbach & Sikdar (2026). "Why So Separate: Analyzing In-Context Learning from a Vector Space Perspective." LREC 2026, pp. 93-106.** [verified]
  - URL: https://aclanthology.org/2026.lrec-1.7/
  - Hidden embeddings of ICL prompts become separable by class. Separability depends on task difficulty, model size and the demonstration labels, and for large models it tracks ICL classification accuracy. The authors use it to select demonstrations.
  - It uses generic separability rather than Sorscher theory.

- **Kirsanov, Chou, Cho & Chung (2025). "The Geometry of Prompting: Unveiling Distinct Mechanisms of Task Adaptation in Language Models." Findings of NAACL 2025.** arXiv:2502.08009. [verified-listing]
  - URL: https://arxiv.org/abs/2502.08009
  - Uses manifold capacity theory to compare how few-shot ICL, instruction prompting and soft prompts reshape representation geometry for sentiment, topic and intent classification.
  - Highlights the effects of label semantics and the input distribution in few-shot ICL. It is the closest statistical-physics-of-manifolds treatment of ICL, but it uses capacity rather than the few-shot prototype SNR.

- **Yang, Cho, Zhong & Inoue (2025)**: see Section 3. ICL accuracy is explained via separability and alignment of query hidden states. [verified]

- **Cho et al. (2025), Hidden Calibration**: see Section 3. A centroid classifier on ICL hidden states outperforms the LLM's own token readout. [verified]

- **Park, Lee, Lubana et al. (2025). "ICLR: In-Context Learning of Representations." ICLR 2025.** arXiv:2501.00070. [verified-listing]
  - URL: https://arxiv.org/abs/2501.00070
  - With enough context, concept-token representations reorganize from pretrained semantic geometry to a context-specified graph geometry. Strong semantic priors resist this reorganization.
  - Relevant to whether pre-context geometry, as used in our theory, is still the right geometry at query time.

- **Lepori, Linzen, Yuan & Filippova (2026). "Language Models Struggle to Use Representations Learned In-Context."** arXiv:2602.04212. [verified]
  - URL: https://arxiv.org/abs/2602.04212
  - Even when in-context representations encode novel semantics, models often fail to use them behaviorally. This is a representation-behavior gap our project could also observe.

- **David & Fomin (2026). "Context Is King: How In-Context Specification Shapes the Geometry of Concepts."** arXiv:2607.24425. [verified]
  - URL: https://arxiv.org/abs/2607.24425
  - A declarative in-context rule can impose cycle or tree geometry on concepts, overriding pretrained priors in larger models, and activation patching shows the geometry is used causally.

- **Lampinen, Li, Hosseini, Bhardwaj & Shanahan (2026). "Linear representations in language models can change dramatically over a conversation."** arXiv:2601.20834. [verified-listing]
  - URL: https://arxiv.org/abs/2601.20834
  - Concept directions (for example, factuality) shift over conversation turns. This also bears on using context-free geometry.

- **Tang, Jiang, Karray & Hu (2026). "In-Context Learning Operates as Concept Subspace Learning."** arXiv:2605.18830. [verified]
  - URL: https://arxiv.org/abs/2605.18830
  - A low-dimensional (~70-dimensional) concept subspace of the residual stream causally mediates ICL in Llama-3-8B relational tasks.

---

## Positioning of this project

**What exists:**
1. **The theory itself** (Sorscher et al. 2022). It has been validated on vision DNNs and macaque IT, and since then on human fMRI (St-Yves et al. 2025). In every case the learner is an external prototype readout, not the network's own behavior.
2. **The theory computed on LLM representations** (Schrage, Irie & Sompolinsky, NeurIPS 2024 workshop). It characterizes the layer-wise signal, bias, dimension and overlap of concept manifolds in LLaMA-3-8B and text-embedding-3-large, and their implied few-shot prototype accuracy. As far as I could verify from the abstract, it does **not** compare to the LLM's in-context categorization behavior.
3. **Geometry vs. ICL behavior** (Xiong et al. COLM 2026; Kalmbach & Sikdar LREC 2026; Yang et al. NeurIPS 2025; Kirsanov et al. NAACL Findings 2025).
   - Xiong et al. is the nearest neighbor. It reports that manifold SNR (citing Sorscher), and especially dimension, correlates with ICL accuracy, and that a prototype learner best describes LLM ICL behavior.
   - Its tasks are axis-defined labelings of sentences, not natural concept-word categories.
   - It uses SNR descriptively on in-context-reorganized representations rather than testing the closed-form `eps_m = H(SNR_m)` prediction, including its dependence on the number of shots m.
4. **Cognitive-science comparisons of LLM ICL** (Wang, McCoy & Steinert-Threlkeld 2024; Bazigaran & Sohn 2025; Binz & Schulz 2023). These predict ICL difficulty from rule complexity or Bayesian models, not from representational geometry.

**What I could not find:** No paper I found takes the Sorscher et al. closed-form few-shot theory (signal, bias, dimension, signal-noise overlap leading to SNR and `H(SNR)`), computes it on an LLM's representations of concept words, and uses it to *predict* the same LLM's in-context few-shot categorization accuracy. The test prompts would look like `dog -> A, cat -> A, tree -> B, ... bat -> ?`, and the prediction would be per concept pair and as a function of m. The search covered the Semantic Scholar citation list of Sorscher et al. (about 140 citing papers), the citations of Xiong et al. and Kirsanov et al., and targeted web, arXiv and OpenReview queries. I also found no study with a three-way comparison of (i) the analytic theory, (ii) a simulated prototype learner on the same LLM embeddings, and (iii) the LLM's actual ICL behavior. A caveat: I could not read the full text of Schrage et al. (2024), so it is unconfirmed whether that paper contains any ICL comparison in its body.

**Novel contributions this project can claim:**
1. **The theory as a behavioral predictor.** It tests whether a closed-form, physics-style theory of few-shot prototype learning, parameterized only by the geometry of the LLM's *own* concept-word representations, quantitatively predicts the LLM's in-context categorization error. That includes the dependence on the number of shots m, and which concept pairs are hard and which are easy.
2. **A three-way decomposition of the gaps.**
   - Theory vs. simulated prototype learner on the same embeddings tests whether the theory's assumptions (Gaussian-like manifolds, large dimension) hold for LLM concept manifolds.
   - Simulated prototype learner vs. LLM ICL tests whether the LLM's in-context classifier behaves like a prototype readout on its representations.
   - The Hidden Calibration (Cho et al. 2025) and Xiong et al. (2026) results suggest a prototype readout is a good model of ICL but also that the LLM's token readout underperforms it. Both points can be tested directly here.
3. **Natural semantic categories with arbitrary labels.** Using concept words from human-curated THINGS categories (Hebart et al. 2019; WordNet sub-orders for fine splits; compare Park et al. 2025) with semantically-unrelated labels (compare Wei et al. 2023; Pan et al. 2023) isolates "task learning" from label priors. This connects the geometric theory to the SUL-ICL and scale literature.
4. **Mechanistic hooks.** The individual SNR terms (signal, bias, dimension, overlaps) give an interpretable account of *why* some category pairs are hard for ICL. It is analogous to St-Yves et al.'s signal-vs-dimension decomposition for cortex, now applied to LLM behavior.

**Closest works to cite and contrast:**
- Schrage, Irie & Sompolinsky 2024 (theory on LLM embeddings, no ICL behavior)
- Xiong et al. 2026 (geometry and SNR correlate with ICL, prototype learner fits behavior; different stimuli, no closed-form prediction)
- Kirsanov et al. 2025 (manifold capacity under prompting)
- Kalmbach & Sikdar 2026 and Yang et al. 2025 (separability predicts ICL accuracy)
- Cho et al. 2025 (prototype readout on hidden states beats ICL)
- Wang, McCoy & Steinert-Threlkeld 2024 (a cognitive theory predicting ICL concept-learning difficulty)

**Design caveats raised by prior work:**
- Representations reorganize in context (Park et al. 2025; Xiong et al. 2026; David & Fomin 2026; Lampinen et al. 2026). The project should compare geometry from context-free word representations against geometry from in-prompt representations.
- Following arbitrary labels depends strongly on scale (Wei et al. 2023), so several model sizes are advisable.
- Representations can encode information that behavior fails to use (Lepori et al. 2026; Cho et al. 2025). A gap between theory and behavior is itself an informative result.
