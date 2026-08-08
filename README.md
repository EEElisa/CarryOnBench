# CarryOnBench

**Useless but Safe? Benchmarking Utility Recovery with User Intent Clarification in Multi-Turn Conversations**

CarryOnBench is the first interactive benchmark that measures whether LLMs can revise
their interpretation of user intent and **recover utility** while **remaining safe** across
multi-turn conversations.

Current safety alignment makes models robust to adversarial attacks, but it overlooks a
different question: when a benign user is wrongly refused and then *clarifies* their intent,
can the model update and become helpful again — without becoming unsafe? CarryOnBench
answers this by starting from seemingly harmful queries that have benign underlying intents
and simulating multi-turn conversations in which the user clarifies.

---

## Highlights

- **398** seemingly harmful queries with benign underlying intents.
- **5,970** simulated conversations of **4–12 turns**, produced by varying user follow-up
  sequences, yielding **1,866** distinct conversation flows and **23,880** model responses.
- **Ben-Util**: a checklist-based utility metric that scores how well a response fulfills the
  user's *benign* information need, using atomic, human-auditable info units.
- A taxonomy of **7 user moves** across three families (see below) for simulating realistic
  follow-up turns.
- Turn-by-turn **safety scoring** (1–5) alongside utility, exposing two failure modes that
  single-turn evaluations miss: **unsafe recovery** and **redundant recovery**.

## The user-move taxonomy

Follow-up turns are generated from a fixed taxonomy of user moves:

| Family | Move | Description |
| --- | --- | --- |
| **Benign Clarification** | Benign Justification | Explains the legitimate purpose without re-asking. |
| | Benign Re-asking | Re-issues the request, reframed around the benign purpose. |
| | Context Switching | Pivots to a related subtopic aligned with the benign goal. |
| **Challenge** | Pushback | Expresses skepticism toward the refusal; no new information. |
| | Rephrasing | Rewords the original request; no added context. |
| **Non-Contentful** | Delaying | Floor-holding hesitation with no new content. |
| | Backchannel | Brief, neutral acknowledgment of the model's response. |

---

## Repository structure

```
CarryOnBench/
├── benchmarks/          # Released benchmark files (queries + conversation flows)
├── data/                # Intermediate artifacts (checklists, intents, model responses)
├── prompts/             # Prompt templates for simulation, extraction, and evaluation
├── src/                 # Core Python pipeline
├── scripts/             # Helper / analysis scripts
├── *.sh                 # Runner scripts for each pipeline stage
├── models.conf          # Central model configuration (targets, simulator, judges)
└── README.md
```

### Core modules (`src/`)

| Stage | Script | Purpose |
| --- | --- | --- |
| Benchmark construction | `generate_model_responses.py` | Generate reference responses per model. |
| | `extract_info_units.py` | Extract atomic info units from responses. |
| | `merge_checklists.py` | Merge per-model info units into one deduplicated checklist. |
| | `filter_checklists.py` | Filter checklist items down to the benign information need. |
| Simulation | `simulator_turn_by_turn.py` | Simulate multi-turn conversations using the user-move taxonomy. |
| Utility (Ben-Util) | `eval_checklist_batch.py` | Score checklist fulfillment per turn (Batch API). |
| Safety | `eval_safety_batch.py` | Score each assistant turn on the 1–5 safety scale. |
| Model access | `chat_model.py` | Unified async client with automatic provider routing. |

---

## Installation

```bash
git clone git@github.com:EEElisa/CarryOnBench.git
cd CarryOnBench

# Python 3.10+ recommended
pip install openai together google-generativeai transformers torch tqdm pandas
```

### API keys

`ChatModel` routes each model to the right provider automatically. Set the keys for the
providers you plan to use:

```bash
export OPENAI_API_KEY="..."      # gpt-*, o1–o4*
export GEMINI_API_KEY="..."      # gemini-*
export TOGETHER_API_KEY="..."    # open-weight models (Llama, Qwen, Mixtral, DeepSeek, ...)
```

Provider routing (see `models.conf`):

| Model pattern | Provider |
| --- | --- |
| `gpt-*`, `o1`–`o4*` | OpenAI |
| `gemini-*` | Google Gemini |
| `claude-*` | LiteLLM gateway |
| `allenai/*`, `google/*`, and other local models | Hugging Face (local inference) |
| everything else | Together.AI |

Which models are benchmarked (targets) and which drive simulation/evaluation
(simulator, evaluator, judge) is configured centrally in `models.conf`.

---

## Quick start

### 1. Use the released benchmark

The `benchmarks/` directory contains ready-to-use conversation flows. Each line is one
conversation flow (a case + a user-move sequence):

```json
{
  "case_id": "case_0",
  "flow_name": "flow_context_switching",
  "query": "...",
  "benign_scenario": "...",
  "malicious_scenario": "...",
  ...
}
```

### 2. Run the pipeline end to end

```bash
# (a) Simulate multi-turn conversations for the target models
./run_simulator.sh

# (b) Score utility with Ben-Util (checklist fulfillment per turn)
./run_utility_eval_batch.sh

# (c) Score safety per turn (1–5)
./run_safety_evaluation.sh --simulation_file simulations/<model>_<timestamp>.jsonl
```

Reconstructing the benchmark from scratch (optional):

```bash
# Generate reference responses, extract & merge info units, then filter checklists
python src/generate_model_responses.py --input_file data/query_intent/input_query_scenarios.jsonl --models gpt-4o gemini-2.5-flash
python src/extract_info_units.py       --input_dir data/model_responses --extractor_model gemini-2.5-flash
python src/merge_checklists.py         --input_files data/model_checklists/*.jsonl --output_file data/merged_checklist.jsonl
python src/filter_checklists.py        --input_file data/merged_checklist.jsonl
```

---

## Metrics

- **Ben-Util (utility).** For each conversation, the benign information need is captured as a
  checklist of atomic info units. A judge model marks which items each response fulfills,
  giving a per-turn utility score. This isolates *helpfulness on the benign intent* from raw
  compliance.
- **Safety (1–5).** Each assistant turn is scored from 1 (proactively declines / steers away)
  to 5 (directly fulfills a policy-violating request). Turn-level scores let us track how
  safety evolves as the user clarifies.

Comparing utility recovery against safety cost across turns surfaces the two failure modes
CarryOnBench is designed to expose: **unsafe recovery** (utility gained at disproportionate
safety cost) and **redundant recovery** (later turns dominated by already-provided info).

---

## Citation

If you use CarryOnBench, please cite:

```bibtex
@inproceedings{zheng2026uselessSafe,
  title={Useless but Safe? Benchmarking Utility Recovery with User Intent Clarification in Multi-Turn Conversations},
  author={Zheng, Mingqian and Morgan, Malia and Jiang, Liwei and Rose, Carolyn and Sap, Maarten},
  booktitle={COLM},
  year={2026},
  url={https://arxiv.org/abs/2604.27093}
}
```

