# Grammar-Based Fine-Tuning for LLM Code Generation in Automated Service Composition

Code, datasets and results of the bachelor thesis *Grammar-Based Fine-Tuning for
LLM Code Generation in Automated Service Composition* (University of Stuttgart,
Institute of Architecture of Application Systems, 2026).

The repository generates training and evaluation data for LLM-based service
composition, fine-tunes a language model on it and evaluates the model on a test
split and on the benchmarks SOCBench-D and RestBench. A sample consists of a natural-language task, the OpenAPI
specifications of one or more services and the solution of the task, given both
as an endpoint sequence and as executable Python glue code.

All OpenAPI documents and all solutions are derived from grammars. Tasks pass a
staged review before they are used, and every sample is checked statically and
by executing its code against mocks of the specifications.

## Approach

```
scenario ──LLM──► ecosystem (2-4 cooperating services)
                     │ per service
                     ├─LLM──► domain model ──compile──► service grammar ──fuzz──► API
                     │                                       │                    │
                     │                      spec set = one fuzzed API per service ◄┘
                     │                                       │
                     │       LLM ──► tasks + plans ──► 6 checking stages
                     │                                       │
                     └──────────► task grammar (specs + sequence + code) ◄──┘
                                             │ fuzz + static check + execution check
                                             ▼
                                      samples.jsonl ──► fine-tuning / chat export
```

1. **Domain models** (`step1_domain_models.py`). An LLM designs an ecosystem of
   cooperating services for a business scenario and, per service, a structured
   domain model: resources with alternative names (aliases), fields, relations
   and lifecycle actions. The model is normalized locally.
2. **Service grammar** (`step2_openapi_grammar.py`). Each domain model is compiled
   into a FuzzingBook grammar. `STATIC_GRAMMAR` holds the domain-independent rules
   (document structure, security schemes, error responses, pagination); the
   compiler adds the domain-specific rules. Choices that depend on each other
   share one alternative, so every derivation is consistent. One grammar produces
   many different services:
   * `<start>` selects a *variant* that fixes naming case, list envelope,
     pagination and resource names (e.g. `Order` or `PurchaseOrder`);
   * every endpoint is an optional node of a path tree, so each derivation exposes
     a different subset of resources and operations (a child endpoint only
     together with its parent).
   `grammar_metrics.py` measures this: Shannon entropy of the derivations, the
   *structural* entropy of the decisions that change the service, and the
   diversity of fuzzed APIs (distinct operation sets, mean Jaccard distance).
3. **Tasks and plans** (`step3_tasks_and_plans.py`). For every set of fuzzed APIs
   an LLM writes tasks together with solution plans. By default, 85 % of the task
   slots must combine several services. Each task passes six stages:

   | Stage | Question | Method |
   |---|---|---|
   | 1 structure | well-formed answer? | structured output (JSON schema) |
   | 2 feasibility | executable against the specifications? | `validate_plan`, one correction attempt |
   | 3 duplicates | same solution as another task? | comparison of call sequences |
   | 4 sense | realistic, achieves the goal, minimal, values in the right fields? | LLM review, one verdict per criterion |
   | 5 unambiguity | uniquely solvable from the text alone? | independent LLM solves the task without the plan; operations must match |
   | 6 execution | does the generated code implement exactly the plan? | execution against mock services (`check_execution.py`) |

   Rejected tasks never reach the dataset; they are listed with stage and reasons
   in `reports/`.
4. **Task grammar** (`step4_task_grammar.py`). Each accepted plan yields a grammar
   whose derivations are training samples: the planned operations are fixed, other
   endpoints and unused services appear as distractors, and the solution code is
   generated from the plan (client library, naming, comments and order of
   independent steps vary). Sequence and code are derived together, so they
   always agree.

Every sample is checked twice before it is written:
* `check_code.py` analyses the code statically against the specifications
  (structural validity, endpoint precision/recall, exact sequence);
* `check_execution.py` runs the code against mock services generated from the
  specifications and verifies that exactly the planned calls are made with
  exactly the planned values (inputs, constants and values returned by earlier
  calls), that request bodies match their schemas and that `run` returns the
  result of the final step.

## Usage

```bash
source .venv/bin/activate        # requires OPENAI_API_KEY in .env (optional: OPENAI_MODEL, OPENAI_TIMEOUT)
cd src/pipeline

python run_pipeline.py                                   # 1 ecosystem, 3 services
python run_pipeline.py --target-tasks 200 --parallel 4   # create ecosystems until 200 tasks passed all stages
python run_pipeline.py --services 1                      # single-API tasks
python run_pipeline.py --scenario "travel booking across flights, hotels and payments"
python run_pipeline.py --reuse ../../output/run_<...> --samples-per-task 20   # rebuild samples without LLM calls

python export_dataset.py ../../output/run_<...> --target code --spec-format compact   # chat records for prompting
python jaccard_reference.py ../../output/run_<...>       # reference values for the Jaccard distance
python check_spec.py some_api.json                       # consistency check of an OpenAPI file
python -m unittest discover -p 'test_*.py'               # offline tests
```

Important options: `--variants` (variants per service grammar, default 4),
`--api-size` (expected endpoints per fuzzed API, default 12), `--spec-sets`,
`--tasks-per-set`, `--samples-per-task`, `--cross-service-share`, `--distractors`,
`--no-judge` (skip stages 4 and 5).

## Fine-tuning

The scripts in `finetuning/` train and evaluate a causal language model on the
dataset. They need the packages in `finetuning/requirements.txt` and a GPU.

```bash
cd src/finetuning
python prepare_data.py ../../output/run_<...> ../../data/dataset.jsonl.gz   # pack a run into one file
python train.py --data ../../data/dataset.jsonl.gz --model google/gemma-4-E4B --out ../../models/gemma4-code
python evaluate.py --run ../../models/gemma4-code --base    # base model, before fine-tuning
python evaluate.py --run ../../models/gemma4-code           # fine-tuned model
```

* `prepare_data.py` writes every sample together with the plan of its task into
  one compressed file. No split is stored.
* `data.py` builds the PyTorch `DataLoader`s. It divides the samples into
  training, validation and test data by ecosystem (default 70/10/20 % of the
  ecosystems, fixed by `--seed`). All samples of a task share one solution, so a
  sample-wise random split would leak test solutions into the training data.
  A training example is the prompt (instruction, task, signature, compact
  service descriptions) followed by the solution; the loss covers the solution
  only.
* `train.py` is a plain PyTorch loop (AdamW, linear schedule, gradient
  accumulation). By default it trains LoRA adapters; `--full` updates all
  weights, `--four-bit` loads the base model quantized. After each epoch the
  validation loss is computed and the best model is saved together with
  `training_config.json` (arguments and the ecosystems of each part).
* `evaluate.py` generates a solution for every test sample and applies the same
  checks as the pipeline: static analysis (`check_code.py`) and execution against
  mock services (`check_execution.py`). It reports syntax validity, endpoint
  precision/recall/F1, exact sequence and the share of solutions that pass the
  execution check. `--base` evaluates the model without fine-tuning.

## Output

Each run writes `output/run_<timestamp>/`:

| Path | Content |
|---|---|
| `config.json` | arguments, seed and model |
| `llm_log.jsonl` | all LLM requests and responses |
| `stats.json` | tasks per stage, samples, code styles, grammar entropy |
| `samples.jsonl` | all samples (not split; see Fine-tuning) |
| `export/<target>_<format>.jsonl` | chat records written by `export_dataset.py` |
| `jaccard_reference.json` | written by `jaccard_reference.py` |
| `reports/<ecosystem>_rejected_tasks.json` | rejected tasks with stage and reasons |
| `eco<nn>_<scenario>/ecosystem.json` | scenario and services |
| `eco<nn>_<scenario>/services/<key>/domain_model.json` | domain model |
| `eco<nn>_<scenario>/services/<key>/grammar.json` | service grammar |
| `eco<nn>_<scenario>/services/<key>/grammar_metrics.json` | entropy and diversity of the grammar |
| `eco<nn>_<scenario>/sets/set_<m>/<key>.json`, `variants.json` | fuzzed APIs used for task generation and their variants |
| `eco<nn>_<scenario>/tasks/<id>/plan.json` | accepted task, inputs and plan |
| `eco<nn>_<scenario>/tasks/<id>/task_grammar.json` | grammar of specs, sequence and code |
| `eco<nn>_<scenario>/tasks/<id>/example_sample.json` | one generated sample |

Sample fields: `id, ecosystem, scenario, task_id, task, inputs,
services_used, specs {key: OpenAPI}, sequence [{service, operationId, method, path}], code`.

## Modules

| Module | Purpose |
|---|---|
| `run_pipeline.py` | orchestration, parallel ecosystems, `--reuse`, statistics |
| `step1_domain_models.py` | scenarios, ecosystem design, domain models, normalization |
| `step2_openapi_grammar.py` | static grammar, compiler, variants, path tree, fuzzing |
| `step3_tasks_and_plans.py` | API summaries, task generation, checking stages 1-5 |
| `step4_task_grammar.py` | task grammar: fixed operations, distractors, code generated from the plan |
| `grammar_metrics.py` | entropy and diversity of grammars |
| `jaccard_reference.py` | reference values for the Jaccard distance (same variant, random subsets, other services) |
| `check_code.py` | static analysis of composition code |
| `check_execution.py` | execution of composition code against mock services |
| `check_spec.py` | consistency checks for OpenAPI documents |
| `export_dataset.py` | prompt format; export to chat records (compact or full specifications, code or sequence target) |
| `llm_client.py` | structured LLM requests with timeout, retries and logging |
| `offline_examples.py` | hand-written services and tasks used by the tests |
| `finetuning/prepare_data.py` | packs a run into one dataset file |
| `finetuning/data.py` | dataset, ecosystem-wise split and `DataLoader`s |
| `finetuning/train.py` | fine-tuning loop (LoRA or full) |
| `finetuning/evaluate.py` | generation on the test ecosystems, static and execution check, `--rescore` |
| `finetuning/benchmark.py` | evaluation on SOCBench-D and RestBench (`--rescore` to score saved answers again) |

## Datasets and results

| Path | Content |
|---|---|
| `data/dataset.jsonl.gz` | dataset v1: 995 samples from 199 tasks (28 ecosystems) |
| `data/dataset_v2.jsonl.gz` | dataset v2: dataset v1 plus 1,996 samples with lookup and abstract tasks (2,991 samples, 93 ecosystems) |
| `results/run1_gemma4-e4b-lora/` | run 1 (base model, dataset v1), plus the base model and the prompted baseline |
| `results/run2_gemma4-e4b-it-lora/` | run 2 (instruction-tuned model, dataset v1) |
| `results/run3_gemma4-e4b-it-lora-v2/` | run 3 (instruction-tuned model, dataset v2) |
| `docs/scripts/` | error analysis, paired tests, tolerant re-scoring of the execution check, memory measurement and benchmark script used in the thesis |

Each result directory contains the training configuration, the loss history and,
per evaluated model, the generated answers with their scores (`*.jsonl`) and the
summary (`*.json`). All numbers of the thesis can be reproduced from these files
without generating new answers, for example:

```bash
cd src/finetuning
python evaluate.py --run ../../results/run2_gemma4-e4b-it-lora --rescore
# test split: clustered by task (five samples per task are not independent)
python ../../docs/scripts/paired_tests.py <answers A>.jsonl <answers B>.jsonl endpoint_f1 execution_passed --cluster task
# tolerant execution check (T1: additional fields, T2: also implied literals);
# --suffix writes copies with the fields execution_t1/execution_t2 for paired_tests.py
python ../../docs/scripts/tolerant_execution.py ../../data/dataset_v2.jsonl.gz <answers>.jsonl --suffix _tol
```

SOCBench-D comparisons in the thesis use `--cluster task`, which groups the ten
requests of one benchmark instance and sector (same five services); RestBench
comparisons use the default (per request).

The benchmarks require a clone of [SOCBench](https://github.com/IAAS/SOCBench)
(`--socbench <path>`). The fine-tuned models themselves are not included.

## Notes

* Fuzzing uses FuzzingBook's `ProbabilisticGrammarFuzzer` with an unlimited random
  expansion phase. With the default limit the fuzzer switches to minimum-cost
  expansion and almost always selects the shortest alternative for documents of
  this size.
* The checks show that a plan is executable and that the code implements it
  exactly; whether a task is sensible is judged by the LLM stages 4 and 5. No real
  service is contacted.
* Full specifications amount to roughly 40k tokens per sample with three services;
  the compact format needs about a quarter of that.

## License

MIT, see [LICENSE](LICENSE).
