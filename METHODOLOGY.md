# CropCare: Methodology and Reproducibility Notes

## 1. Study objective

CropCare is a safety-oriented crop-disease advisory system for Potato, Tomato,
and Rice. It accepts either a typed farmer question or a leaf image, produces a
structured crop/disease assessment, retrieves treatment evidence from a curated
knowledge base, checks whether that evidence is strong enough to use, and then
selects an actionable recommendation subject to a weather constraint.

The central design requirement is conservative factuality: the system must not
invent a disease name, chemical name, or dosage. When the evidence is weak or
the crop is unsupported, the system abstains or redirects. A language model is
used only to interpret multimodal input and/or phrase already-verified evidence;
it is not the source of treatment facts.

This document describes the executable implementation in this folder. It is a
methods and reproducibility document, not a claim that the system has been
validated for agronomic efficacy in field trials.

## 2. Reproducible data snapshot

The current files, rather than descriptive summaries from an earlier project
state, are treated as the source of truth.

| Asset | Current snapshot | Use |
|---|---:|---|
| `Full_KB_Dataset.csv` | 86 rows; 17 unique crop-disease documents; 26 distinct source strings | Verified treatment evidence |
| `Crop_QA_Dataset.csv` | 5,783 farmer Q&A rows | Query understanding and general farming answers |
| CNN label file | 10 raw labels | Image classification |

The knowledge base currently contains four Potato diseases, three Rice diseases,
and ten Tomato diseases. Each document is formed by grouping rows with the same
`(Crop, Disease)` key. The intended treatment fields are `symptoms`,
`favourable`, `pesticides`, `physical_biological`, and `preventive`. The loader
preserves additional feature labels if they occur in the CSV, but downstream
action optimization reads the exact `physical_biological` and `pesticides` keys.

The current `Dosage_Verified` values are treated as controlled data values, not
as free-form interpretation: `Available - see Description`, `Not available`,
and `Not available - LOW CONFIDENCE`. In the current CSV, 80 rows are marked
`Not available`, four are marked `Available - see Description`, and two are
marked `Not available - LOW CONFIDENCE`.

The Q&A data contains 2,621 Rice rows, 1,629 Potato rows, and 1,533 Tomato
rows. It is used for similarity-based query interpretation, not as a source of
pesticide or dosage facts. Treatment facts are taken only from the grouped
knowledge base.

`PROJECT_CONTEXT.md` describes a later 141-row/42-disease expansion, but that
expansion is not present in the current `Full_KB_Dataset.csv`. This distinction
must be resolved before a paper reports the larger inventory. No missing disease
or treatment rows are fabricated here.

## 3. System architecture

The system has two input routes that merge before evidence retrieval:

```text
typed question ──> query understanding ───────────────┐
                                                       ├─> structured context
leaf image ──────> CNN / multimodal identification ───┘
                                                            │
                                 broad case ─> recent-weather candidate ranking
                                                            │
                                                hybrid KB retrieval
                                                            │
                                                evidence verification
                                                            │
                                         weather-constrained optimization
                                                            │
                                             explainable recommendation
                                                            │
                                                controlled LLM phrasing
```

The shared downstream interface is `(crop, disease)` for a specific case or
`(crop, disease_candidates)` for an ambiguous case. Consequently, treatment
retrieval, abstention, optimization, source display, and response safety do not
depend on whether the initial signal came from text or an image.

## 4. Text query understanding

`query_understanding.py` first detects supported crops with word-boundary
patterns for Potato, Tomato, and Rice/Paddy. It then applies the following
ordered logic:

1. Exact disease-name matching against diseases already present for the detected
   crop.
2. Typo-tolerant disease matching using character-level `SequenceMatcher`
   similarity over token windows. A match is accepted only at a threshold of
   0.75 and only if the returned label already exists in the knowledge base.
   For example, `vertculum wilt` resolves to the existing `Verticillium Wilt`
   entry; it does not create a new disease.
3. Hybrid TF-IDF search over the 5,783-row Q&A dataset. Word bigrams and
   character word-boundary n-grams are combined as

   `Q = 0.6 * cosine(word TF-IDF) + 0.4 * cosine(character TF-IDF)`.

   A Q&A similarity below 0.25 is not trusted for disease inference. When a
   sufficiently similar Q&A row explicitly contains a known disease, the
   result is labeled `qa_inferred`.
4. If the farmer's message contains disease signals but no specific disease can
   be identified, all known diseases for that crop are returned as broad,
   initially equal-weight candidates. If the message does not look disease
   related, it is classified as `general_qa` instead of being forced into the
   disease pipeline. If no supported crop is detected, it is `out_of_scope`.

This intent gate is important for questions such as “How much urea should I
apply for potato?”: the crop is supported, but the request is not automatically
treated as a disease diagnosis.

## 5. Image and multimodal identification

The frozen v4 inference CNN is loaded from
`training_v4/unified_crop_model_v4_large_infer.keras` with the custom
`ContrastEnhance` layer and preprocessing used during training. Images are
resized to 224 x 224 and passed as raw 0-255 values; an additional manual
division by 255 is intentionally not applied. The explicit 17-class mapping in
`image_classifier.py` converts model labels into canonical Crop/Disease names.

Healthy outputs terminate in a healthy-status response and do not enter disease
treatment retrieval. Calibrated predictions below the 0.70 classifier-confidence
threshold pass the top same-crop disease candidates downstream as normalized
broad weights.

The web application adds a multimodal identification layer. A confident CNN
classification is used directly; when the CNN is broad or unavailable, Gemini
receives only the supported crop/disease list and the farmer's text/image
context. Gemini must return structured JSON and is explicitly prohibited from
returning treatment, pesticide, chemical, or dosage advice. The resulting
canonical label is still checked by the deterministic knowledge-base pipeline.
Leaf-image prompts exclude conditions whose diagnostic symptoms are only on a
tuber, root, or fruit, because such conditions cannot be established from a
leaf image alone.

When both image and text are supplied, a confident image/text disagreement is
surfaced rather than silently discarded. If the image is broad but the text
names a known disease for the same crop, the specific text signal can replace
the uncertain image signal.

## 6. Broad-candidate ranking and weather sources

The two weather sources answer different questions and are intentionally not
merged:

- `NASAPowerClient` retrieves recent daily observations, using a short reporting
  lag. These observations help answer “which disease candidate is more
  compatible with recent conditions?”
- `OpenWeatherMapProvider` retrieves a forecast for the next 24 hours. This
  forecast helps answer “should a pesticide spray be delayed because rain is
  expected?”

For broad candidates, `weather_candidate_ranking.py` parses each disease's
free-text `favourable` section. Explicit numeric temperature/humidity ranges
are scored directly. Where no numeric range exists, documented keyword bands
such as warm/cool/hot/cold and humid/dry are used as heuristic signals. Rain
keywords receive a positive match when recent accumulated rainfall exceeds the
implemented threshold. Missing or non-weather descriptions receive a neutral
low-confidence score rather than being treated as evidence against a disease.

The weather score is normalized over the candidate set. If a trained
hyperbolic embedder is supplied, it is blended as:

`C_i = 0.75 * weather_i + 0.25 * hierarchy_i`.

Weather remains the dominant case-specific signal; hierarchy is only a
structural prior. If NASA POWER is unavailable, the system explicitly reports
the failure and keeps the equal-weight candidate list rather than pretending
that weather was used.

## 7. Hybrid retrieval and evidence verification

`rag_retrieval.py` groups the CSV into one structured document per crop-disease
pair. Each document contains the available feature sections, sources, and
feature-specific dosage statuses.

Retrieval follows three steps:

1. A normalized exact `(crop, disease)` match receives score 1.0.
2. Otherwise, retrieval is restricted to the requested crop and ranks documents
   with the same hybrid TF-IDF representation used above: 0.6 word-level
   similarity plus 0.4 character-level similarity.
3. In a broad case, each candidate's exact-match score is multiplied by its
   weather/hierarchy weight before verification. This prevents a candidate from
   passing merely because its name exists while the system is still uncertain
   which candidate is correct.

The verification threshold is 0.30. A result below the threshold becomes
`abstain`, including the best matching document for traceability, but it is not
passed as a verified treatment recommendation. An unsupported crop with no
knowledge-base document also abstains. This threshold is a safety gate, not a
parameter to relax merely to increase coverage.

The design deliberately uses TF-IDF rather than a heavy sentence-embedding
model. The current KB is small, the representation is offline and
auditable, and word-plus-character matching handles classifier naming variants
and small spelling differences. If the KB grows substantially, the retrieval
internals can be replaced without changing the grouping, verification, or
downstream safety interfaces.

## 8. Candidate actions and constrained optimization

For a verified disease document, the optimizer constructs up to two real
candidate actions:

- the `physical_biological` action, when present; and
- the `pesticide` action, when present.

Preventive text is kept separately as an ongoing practice and is always shown
when available. It is not incorrectly treated as a competing spray action.

Each action starts at 1.0. The implemented objective adds 0.50 when the dosage
status for that action starts with `Available`, subtracts 0.30 for a
`LOW CONFIDENCE` dosage status, and adds a 0.15 non-chemical safety tie-break
to the physical/biological action.

The forecast constraint is applied before selection. If the maximum precipitation
probability in the checked 24-hour window is at least 0.50, the pesticide
candidate is marked infeasible with an explicit reason. The optimizer then
selects the highest-scoring feasible candidate. All candidates, including an
infeasible pesticide option and its evidence text, remain available for the
explanation trail; only the selection is constrained. This avoids the unsafe
failure mode where weather blocking causes the system to falsely claim that
chemical information does not exist.

The data records dosage verification for a feature-category block, not for each
chemical inside a free-text block. Therefore the system never ranks individual
chemicals as if it had evidence distinguishing them. A pesticide block is one
candidate action, and its wording remains grounded in the corresponding KB
entry.

## 9. Hyperbolic hierarchy signal

The optional structural signal is a genuine Poincare-ball embedding based on
the hierarchy present in the data:

`ROOT -> Crop -> Disease -> Feature category`.

`hyperbolic_embeddings.py` implements the Poincare distance, its closed-form
gradient, Riemannian-gradient scaling, projection into the open unit ball,
gradient clipping, negative sampling, and a decayed learning rate directly with
NumPy. The current demonstration uses dimension 5, seed 42, 200 epochs, a
20-epoch burn-in, and up to 10 negative samples per edge. Disease nodes closer
to their crop node receive a larger normalized structural weight.

On the current 17-document snapshot, the executable sanity check produced:

| Measure | Value |
|---|---:|
| Mean same-crop disease distance | 0.066 |
| Mean different-crop disease distance | 0.119 |
| Hierarchy preserved (`intra < inter`) | True |

The training loss in the demonstration rose slightly from approximately 2.398
at epoch 0 to 2.456 at epoch 150. This is reported rather than hidden: points
can spread toward the Poincare boundary while the relative hierarchy improves,
so raw loss monotonicity is not the sole acceptance criterion here.

The hierarchy is shallow and small. Hyperbolic geometry gives a clear
cross-crop separation signal in this sanity check, but its ability to
disambiguate sibling diseases within one crop is modest. It is therefore a
25%-maximum complementary prior, never a replacement for current weather or
verified evidence.

## 10. Controlled language generation

`llm_responder.py` uses a three-band policy:

| Band | Condition | Allowed behavior |
|---|---|---|
| 1 | Verified evidence | Rephrase only the verified crop, disease, action, timing, dosage-status, and preventive text supplied by the pipeline |
| 2 | In-scope crop but weak match | General non-chemical guidance only; explicitly state that the diagnosis is unconfirmed; no specific chemical or dosage |
| 3 | No supported crop/document | Redirect to supported scope; no LLM treatment generation |

The application prints confidence, selected action, rejected constraints, and
deduplicated sources separately from the natural-language answer. This makes
the explanation auditable even if the language model omits a detail in its
paraphrase. The LangChain agent follows the same principle: its model decides
which validated tool to call and maintains conversation context, but tool
returns remain the only source of treatment facts.

## 11. Literature comparison

| Line of work | Primary contribution | Limitation for a safe farmer advisory | What CropCare adds |
|---|---|---|---|
| Mohanty, Hughes & Salathé (2016) [1] | CNN-based image diagnosis over PlantVillage leaf images; demonstrates the feasibility of smartphone-assisted disease recognition | Image classification alone does not verify treatment evidence, dosage provenance, or abstention in an unfamiliar case | Keeps the image route, but adds a structured evidence gate, source traceability, and safe abstention |
| Ferentinos (2018) [2] | CNN models for 58 plant-disease/healthy classes using 87,848 images; reports high closed-set classification performance | Closed-set image accuracy does not establish that a pesticide or dosage is appropriate for a particular farmer's context | Separates visual identification from treatment retrieval and treats low confidence/broad labels as unresolved candidates |
| Lewis et al. (2020) [3] | Retrieval-augmented generation combines a generator with non-parametric external memory for knowledge-intensive tasks | General RAG does not by itself impose crop scope, action feasibility, dosage-category semantics, or safety abstention | Uses a small auditable KB, exact/hybrid retrieval, a fixed verification threshold, and constrained action selection before phrasing |
| Nickel & Kiela (2017) [4] | Poincare embeddings represent hierarchical symbolic data in hyperbolic space | A shallow, small crop-disease tree provides only a modest within-crop prior | Uses genuine hyperbolic geometry as a bounded auxiliary ranking signal, validates hierarchy preservation, and states the scale limitation |
| CropCare (this system) | Multimodal identification, structured retrieval, evidence verification, weather-aware candidate ranking, constrained recommendation, and controlled response generation | Current coverage is limited to the data snapshot and has not been established by field efficacy trials | Makes the safety boundary and abstention behavior explicit and inspectable at every stage |

The comparison is intentionally scoped: the contribution is not a claim that
the CNN or TF-IDF retriever is novel in isolation. The engineering contribution
is the safety-preserving composition of these components, especially the hard
boundary between identification, verified evidence, feasibility-constrained
actions, and language generation.

## 12. Verification protocol and current results

The following checks were run against the current files:

- `python test_retrieval_demo.py` completed successfully. It verified exact
  matches, classifier-style naming, broad weighted retrieval, an unknown
  in-scope disease abstention, and an unsupported crop abstention.
- Tomato Verticillium Wilt returned `verified` and retained its knowledge-base
  prevention/caveat text.
- An unsupported wheat question returned `out_of_scope` at query understanding
  and no treatment recommendation was produced.
- “How much urea should I apply for potato?” returned `general_qa`, not broad
  disease routing.
- “vertculum wilt on tomato” returned the existing Tomato Verticillium Wilt
  entry through the 0.75 typo-tolerant matcher.
- With `MockWeatherProvider`, clear weather selected the pesticide candidate at
  score 1.50; rain made that candidate infeasible and selected the
  physical/biological action at score 1.15.
- `python hyperbolic_embeddings.py` preserved the hierarchy on the current
  snapshot with the distances reported above.

The two live-weather demo scripts require `OPENWEATHER_API_KEY` in the process
environment and therefore do not run in an environment where only the local
`.env` location values are present. The offline mock-weather check above is the
reproducible test for optimization behavior. The local environment used for
this audit also lacks TensorFlow, so the CNN and full LangChain import path
require installation from `requirements.txt` before they can be rerun here.

Before publication, the following must be frozen and recorded: the exact KB
CSV version, the actual disease count, the CNN training/test split and external
image performance, the LLM model identifier and API date, the farmer's real
coordinates or a de-identified location protocol, the NASA/OpenWeather query
dates, and an agronomist-reviewed evaluation set for abstention and treatment
faithfulness.

## References

[1] S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using Deep Learning for
Image-Based Plant Disease Detection,” *Frontiers in Plant Science*, 7:1419,
2016. https://doi.org/10.3389/fpls.2016.01419

[2] K. P. Ferentinos, “Deep learning models for plant disease detection and
diagnosis,” *Computers and Electronics in Agriculture*, 145, 311–318, 2018.
https://doi.org/10.1016/j.compag.2018.01.009

[3] P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive
NLP Tasks,” *Advances in Neural Information Processing Systems 33*, 2020.
https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html

[4] M. Nickel and D. Kiela, “Poincaré Embeddings for Learning Hierarchical
Representations,” *Advances in Neural Information Processing Systems 30*,
2017. https://papers.nips.cc/paper/2017/hash/59dfa2df42d9e3d41f5b02bfc32229dd-Abstract.html
