# Benchmark test specs

Rules for the `vllm bench serve` specs in `decoder-serving/`, `encoder-serving/` and `power-use-cases/`.

## Folder structure

```text
vllm-benchmarks/
├── decoder-serving/    # generative models
│   └── <model>.yaml
├── encoder-serving/    # pooling models: embedding, classification, token classification
│   └── <model>.yaml
└── power-use-cases/    # Power (ppc64le) use-case workloads
    └── <model>.yaml
```

- The structure is flat: no further subfolders.
- Each folder has exactly one YAML file per model. All test cases of a model in that folder go into this file, whatever their tensor-parallel size, dataset or labels.
- `<model>` is the Hugging Face model name without the organization, e.g. `granite-4.2-8b.yaml` for `ibm-granite/granite-4.2-8b`. Differently quantized checkpoints are different models, e.g. `granite-4.2-8b-fp8.yaml`.

## File structure

A file consists of a `defaults` object and a `tests` list. The effective test case is `defaults` plus the fields of the `tests` entry; the four objects below are combined key by key.

| Field | Type | Content |
|---|---|---|
| `test_name` | string | Unique name of the test case, only in `tests`, see [Test names](#test-names). |
| `labels` | list | Suites the test case belongs to, only in `tests`, see [Labels](#labels). Optional. |
| `server_health_timeout` | integer | Seconds to wait for the server to become healthy. |
| `environment_variables` | object | Environment variables of the server. |
| `server_parameters` | object | Options of `vllm serve`, without the leading `--`. |
| `parameters` | object | Options of `vllm bench serve`, without the leading `--`. |
| `container_parameters` | object | Container resources, e.g. `container_memory`. |

## Rules

1. **Sort keys.** The keys inside `environment_variables`, `server_parameters`, `parameters` and `container_parameters` are sorted alphabetically, in `defaults` and in `tests`.
2. **Keep test cases minimal.** A field with the same value in all test cases of the file goes into `defaults`, except `labels`. A test case only contains its `test_name`, its `labels` and the fields that are not shared by all test cases.
3. **Avoid overrides.** Set a field either in `defaults` or in test cases, preferably not in both. If some test cases need a different value, or must not set the field, prefer removing it from `defaults` and setting it in each test case that needs it. For the four objects this applies to each key, not to the object as a whole. If a test case does override a field, its value takes precedence.
4. **Do not hardcode dataset paths.** Use a placeholder, see [Datasets](#datasets).

## Test names

`test_name` is a unique, human-readable identifier of the test case.

- It is unique across all files and contains no `/`, since it names the result files.
- It may encode the model name, tensor-parallel size, dataset and other fields that help to tell test cases apart. There is no strict scheme; what to include is up to human judgement.
- It is not a source of metadata. ClickHouse, including the ingestion into it, must never make assumptions about the metadata of a run based on its `test_name`. Metadata comes from the fields of the test case.

> **TODO:** the uniqueness of `test_name` will be tested later.

## Labels

A test case can carry any number of these labels:

| Label | Use |
|---|---|
| `minimal` | A short set for a quick check. |
| `base` | The default set: automated runs and evaluating a change. |
| `reference` | The configs used for reporting and decisions. |
| `power-applications` | The Power use-case workloads. |

`labels` is always set in the test case and never in `defaults`, even if all test cases of a file have the same labels.

## Datasets

`dataset-path` is one of these placeholders, never a path on a specific host:

| Placeholder | `dataset-name` | Content |
|---|---|---|
| `${SPYRE_AIOPS_DATASET}` | `custom` | Recorded agentic trace: aiops |
| `${SPYRE_ALL_SEQUENCES_TRUNCATED_32K_DATASET}` | `custom` | Recorded agentic trace: all sequences, truncated to 32k |
| `${SPYRE_CICS_DATASET}` | `custom` | Recorded agentic trace: cics |
| `${SPYRE_DB2_DATASET}` | `custom` | Recorded agentic trace: db2 |
| `${SPYRE_IMS_DATASET}` | `custom` | Recorded agentic trace: ims |
| `${SPYRE_RANDOM_IMAGES_224_DATASET}` | `custom_image` | Random images, 224x224 pixels |
| `${SPYRE_TLS_DATASET}` | `custom` | Recorded agentic trace: tls |

Synthetic prompts (`dataset-name: random`) are supported as well and need no `dataset-path`.

The resolution of the placeholders is outside the scope of the PR that introduces these specs and will be addressed in the future.
