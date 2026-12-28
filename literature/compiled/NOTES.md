# Constructing compiled language models

Research review, 21 December 2026. Newest first by first preprint year; publications and revisions are identified separately. Context: literature/abstraction/NOTES.md and poyaysis/ex59, ex60, ex65–67. This targeted review does not establish exhaustive priority.

## Scope and finding

Compilation means constructing an executable predictor or neural weights from programs, grammars, statistical sequence models or corpus-derived representations. Implementing a specified algorithm, estimating a distribution, and predicting natural language well are different achievements. Kernel optimization, quantization and serving an already trained transformer are outside scope.

The closest precedents are Tracr/ALTA for program-to-transformer weights, Svete–Cotterell for statistical LM-to-transformer constructions, and spectral weighted-automaton learning for corpus-to-executable prediction. The general claims “first compiled transformer” and “first language model without backpropagation” are untenable. The empirical subspace-discovery recipe may be distinctive; its predictive contribution remains less secure.

## 2026: specifications compiled through learned weight generators

**Zhang et al., Program-as-Weights: A Programming Paradigm for Fuzzy Functions.** [Primary record](https://arxiv.org/abs/2607.02512): submitted 2 July 2026, revised 7 November 2026, v2. These are verified preprint dates; conference status was not independently established here.

A learned compiler emits adapters from a natural-language function specification for execution by a frozen interpreter. Pretraining and compiler training supply substantial learning. The abstract reports a 4B compiler, 0.6B Qwen3 interpreter and 10M-example FuzzyBench; evaluation concerns reusable fuzzy functions rather than general corpus language modelling. This is close to executable linguistic behavior compiled into weights, but it does not construct language competence without pretrained models. Its comparison with prompting Qwen3-32B is task-specific, not a perplexity comparison.

Unresolved leads: searches found “Compile by Training: Turning Natural-Language Specifications into Local Neural Functions,” associated with 2609.04199 through a noncanonical mirror, and news about a RISC-V processor compiled into Qwen weights. Neither was verified sufficiently in primary sources to use as a priority-bearing result. The latter would establish algorithm execution inside a pretrained LM, rather than constructing its language distribution. Follow up with canonical papers and repositories.

## 2025 publication / 2024 preprint: ALTA

**Shaw et al., ALTA: Compiler-Based Analysis of Transformers.** [Primary record](https://arxiv.org/abs/2410.18077): 23 October 2024 v1; 19 June 2025 v2. The [author bibliography](https://www.cs.tau.ac.il/~joberant/publications.html) identifies TMLR 2025; OpenReview's forum returned a browser challenge. Do not date the journal publication to the preprint year.

ALTA compiles explicit programs to transformer weights, including Universal Transformers with loops and shared layers. Variables, attention and transition rules specify the algorithm; compilation realizes them as neural operations. Discovering the algorithm by gradient training is unnecessary for this path. Separate execution-trace supervision experiments investigate learnability. Demonstrations include parity, addition and SCAN compositional generalization. These are algorithmic benchmarks, not broad natural-language evaluation. Program state and iteration count are scale resources; length-invariant algorithms do not imply constant execution cost. This is a very close precedent for constructing an entire executable block and extends beyond Tracr's straight-line setting.

Adjacent: [Zhai et al., Transformers are Efficient Compilers, Provably, COLM 2025](https://proceedings.colm.cc/paper_files/paper/2025/hash/1ec299a5229034141e58aeded0d0b9de-Abstract-Conference.html). Cybertron supports constructive transformer arguments for AST construction, symbol resolution and type analysis on Mini-Husky under bounded structural depths. Here a transformer performs compilation tasks; it does not output a new general LM. Useful architectural context, but a different direction of compilation.

## 2024: specified statistical LMs to transformer weights

**Svete and Cotterell, Transformers Can Represent n-gram Language Models.** [Preprint](https://arxiv.org/abs/2404.14994): submitted 23 April 2024; revised 20 June 2024, v3. [NAACL 2024 publication](https://aclanthology.org/2024.naacl-long.381/).

The source is a specified n-gram probability model. Constructed attention retrieves bounded history and the remaining network implements conditional probabilities. Exact representation uses hard or sparse attention; it is not automatically an exact ordinary softmax-attention implementation. Estimating source counts and smoothing remains learning outside the conversion. Scale depends on alphabet and history order, with potentially large history tables; this is a representational construction rather than foundation-model-scale validation. Crucially the target is a distribution over strings, not simply acceptance of grammatical strings. This blocks novelty claims for the broad statistical-model-to-transformer idea.

**Svete et al., Can Transformers Learn n-gram Language Models?** [3 October 2024 preprint](https://arxiv.org/abs/2410.03001); [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.550/). This tests learning, not compilation: classic smoothing wins for arbitrary random next-symbol tables, whereas transformers benefit when conditional probabilities share representation parameters. Synthetic probability-model evaluation separates expressibility from successful estimation. Smoothed n-grams are an essential baseline for the local experiments.

## 2024 · Calculated weights for subject–verb agreement

**Javier Ferrando and Marta R. Costa-jussà.** [On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task](https://aclanthology.org/2024.findings-emnlp.591/). Findings of EMNLP 2024.

In Gemma 2B, one attention head carries much of the signal about whether the subject is singular or plural. A small group of neurons in the final feed-forward layers reads that signal. The authors identified a direction for grammatical number in English and used it to flip the model’s predicted verb number in Spanish. That intervention gives causal evidence that the two languages share part of the circuit.

**What we could calculate.** The paper analyzes a trained model. It leaves open how to construct the weights directly. A first test would give a head the job of retrieving the subject’s number across an intervening noun, as in “the dog near the trees runs.” Vary the number of each noun independently. Then reverse only the head’s number signal and measure whether the preference between “runs” and “run” reverses. This tests whether the decoder uses the information the head retrieves.

## 2023: explicit programs, grammar inference computations and recurrent distributions

**Lindner et al., Tracr: Compiled Transformers as a Laboratory for Interpretability.** [Primary record](https://arxiv.org/abs/2301.05062): submitted 12 January 2023, revised 3 November 2023, v5; NeurIPS 2023.

RASP programs become decoder-only transformer weights through intermediate representations and allocated residual-stream subspaces. Both attention and MLP computations are constructed. Supported programs require no ordinary gradient training. Finite vocabulary, bounded sequence domains and supported operations restrict compilation. Small algorithmic programs and known-circuit interpretability experiments supply evaluation, not competitive natural-language perplexity. This is the strongest direct precedent against priority for a fully compiled transformer block. Ex60's source is empirical features rather than a program, but consequently lacks a program-level behavioral specification.

**Zhao et al., Do Transformers Parse while Predicting the Masked Word?** [Primary record](https://arxiv.org/abs/2303.08117): submitted 14 March 2023; revised 16 October 2023, v2. Constructive analysis connects moderate-size masked transformers with approximate Inside–Outside execution for an English PCFG. Grammar probabilities specify the inference problem; acquiring an unknown grammar from text is separate. Masked prediction and parsing are distinct from causal generation. This offers a useful grammar-to-network bridge, but numerical bounds and benchmark tables need full-PDF follow-up before quantitative comparison.

**Svete and Cotterell, Recurrent Neural Language Models as Probabilistic Finite-state Automata.** [8 October 2023 preprint](https://arxiv.org/abs/2310.05161). Distributional representation and space-cost results relate simple RNNs to a restricted probabilistic automaton class. Representation size grows with states and alphabet. This is a theoretical conversion precedent, not a large corpus compiler. Later publication/version history was not resolved in this pass.

## 2021: the source language for transformer programs

**Weiss, Goldberg and Yahav, Thinking Like Transformers.** [ICML 2021, PMLR 139:11080–11090](https://proceedings.mlr.press/v139/weiss21a.html). RASP expresses sequence algorithms through selections and aggregations aligned with transformer computation. It provides a programming and reasoning framework; distinguish it from Tracr's later executable weight compiler. Small symbolic tasks are the relevant scale, not general natural-language prediction. It suggests an intermediate representation for future discovered algorithms, while leaving discovery and probability estimation open.

## 2019: spectral corpus statistics to an executable LM

**Interpolated Spectral NGram Language Models.** [ACL 2019 primary paper and PDF](https://aclanthology.org/P19-1594/). Corpus moments support spectral weighted-automaton models combined with n-gram prediction. Learning occurs through statistical estimation, low-rank factorization and model combination. This is close to corpus-to-executable prediction despite a non-transformer target. The paper addresses the mismatch between moment-matching objectives and probabilistic language evaluation. Arbitrary spectral weights need care with negativity and normalization before being treated as generative probabilities. Natural-language LM evaluation makes this a more practical comparator than algorithmic compilation demonstrations. Exact corpus sizes, ranks and perplexities were not extracted here; inspect the PDF before numerical comparison.

## 2009 publication / 2008 preprint: predictive operators from observations

**Hsu, Kakade and Zhang, A Spectral Algorithm for Learning Hidden Markov Models.** [26 November 2008 preprint](https://arxiv.org/abs/0811.4413); [COLT 2009 author paper](https://www.cs.columbia.edu/~djhsu/papers/hmm-colt.pdf). Low-order observable moments, SVD and matrix operations construct a sequence predictor under rank and separation assumptions. This is statistical learning without gradient descent. Observation dimension, predictive rank and conditioning govern resources. It is foundational context for corpus-derived operators, not evidence that ex59's low-commutator projectors are predictive sufficient states. Its language relevance is methodological rather than a demonstrated competitive natural-language system.

## 1995 and 1994: executable grammars and corpus-driven structure construction

**Stolcke, An Efficient Probabilistic Context-Free Parsing Algorithm that Computes Prefix Probabilities.** [Computational Linguistics 21(2), June 1995](https://aclanthology.org/J95-2002/). A supplied stochastic grammar becomes an incremental predictor via probabilistic Earley parsing. Prefix probabilities support next-token conditionals; grammar estimation is separate, with expected rule counts available for reestimation. Grammar size, ambiguity and prefix length govern execution cost. This establishes an older grammar-to-language-predictor route without neural training, but does not compile transformer weights.

**Stolcke and Omohundro, Inducing Probabilistic Grammars by Bayesian Model Merging.** [13 September 1994 preprint](https://arxiv.org/abs/cmp-lg/9409010). Corpus-derived initial structures are merged using Bayesian fit and complexity criteria to construct probabilistic grammars/automata. Structure search and probability estimation are learning. The connection to recurring-abstraction discovery is direct at that level; neither neural compilation nor modern scale follows. Publication history and experimental sizes require follow-up.

Earlier foundations include finite-state realization, weighted automata and classical n-gram estimation. This review reaches foundational executable grammar/statistical constructions, but does not complete their pre-1994 genealogy; no earliest-ever claim is justified.

## Local contribution and limits on novelty

Ex59 uses PPMI/SVD corpus coordinates, passage lag operators, approximate reducing projectors and recurrent clusters, then factors selected projectors into attention weights. At 5,000 TinyStories this processes about 1.04M tokens and selects twelve rank-one heads. Ridge next-token decoding is supervised learning. Exact bilinear score checks establish implementation, not preservation of a source distribution. Position-free heads discard order at execution despite ordered discovery.

Ex60 constructs a residual block and tied thresholded FFN. Head-only top-1 is 8.355%; the residual configuration reaches 17.754% and discovered FFN 17.793%. The residual comparison changes several factors, and random FFNs are close. Running the block establishes construction, while useful discovery and semantic preservation remain unsupported.

Ex65 represents ordered spans through width five implicitly with products of token inner products. The 464 multi-token recurrent clusters at 5,000 stories disappear under reported shuffled controls but concentrate near stock openings. Ex66 expands to 384 heads; concatenated responses and validation-based selection improve held-out accuracy, while averaging largely does not. Validation selection is learning and must be counted. Ex67 mixes widths one through five: 21.945% versus 20.714% top-1 on 102,763 positions from 500 test stories. Random directions within chosen source spans largely preserve the gain, weakening attribution to exact discovered directions. Source passage selection remains unresolved. Explicit span preprocessing must be disclosed when claiming ordinary token-input transformer compilation.

A defensible contribution is the particular reproducible corpus-derived feature recipe, executable attention computations and decoder fitting without backpropagation. Prior work already establishes general transformer compilation and non-gradient sequence estimation. The discriminating question is whether the discovery criterion adds value beyond passage selection, generic ordered features and validation search.

## Useful follow-ups

1. Compare smoothed n-grams, spectral automata and matched random features on identical tokens and story splits. Add calibrated log loss/perplexity; ridge scores need an explicit probability mapping fitted without test access.
2. Begin with a known n-gram or PCFG distribution, construct the target network and verify probability preservation within its attention and length assumptions. Separate source estimation from compilation error.
3. Match source passages, candidate count, dimension, branch norm, regularization and validation budget across discovered, PCA and random directions. Add uniformly sampled passages to test selection effects.
4. Define the compiler's intermediate representation and preservation contract: source statistics/program, emitted components, causal context, numerical tolerance and behavioral domain. Commutator residual alone is not a prediction guarantee.
5. Report discovery, selection, fitting and execution costs separately. Implicit tensor products avoid allocating 64^5 coordinates but do not eliminate candidate search or decoding costs; dense pairwise discovery already limits scaling.

## Search scope and gaps

Search proceeded from 2026 backwards using compiled-language-model, transformer-compilation/weights/corpus, Program-as-Weights, ALTA, n-gram, grammar/Inside–Outside and spectral-automata queries. Primary records inspected included arXiv, ACL Anthology, PMLR, COLM proceedings and an author-hosted COLT paper. Search-result relative ages were not treated as bibliographic dates. Version records and publication venues are separated above; unresolved claims remain marked.

Coverage is strongest for Tracr/ALTA and n-gram constructions, weaker for late-2026 systems, detailed benchmark tables, grammar-to-neural constructions, reservoir/fixed-feature sequence models, other learned weight generators, and pre-1994 realization theory. This was not an exhaustive citation-network, PDF or repository audit. Full papers and artifacts should be checked before asserting exact parameter bounds or reproducing performance. Inference optimization and transformers performing compiler tasks were filtered by whether they actually construct the predictor or its weights.
