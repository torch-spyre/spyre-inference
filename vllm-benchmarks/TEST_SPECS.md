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
| `test_name` | string | Name of the test case, only in `tests`. Unique across all files, without `/`, since it names the result files. |
| `labels` | list | Suites the test case belongs to, see [Labels](#labels). Optional. |
| `server_health_timeout` | integer | Seconds to wait for the server to become healthy. |
| `environment_variables` | object | Environment variables of the server. |
| `server_parameters` | object | Options of `vllm serve`, without the leading `--`. |
| `parameters` | object | Options of `vllm bench serve`, without the leading `--`. |
| `container_parameters` | object | Container resources, e.g. `container_memory`. |

## Rules

1. **Sort keys.** The keys inside `environment_variables`, `server_parameters`, `parameters` and `container_parameters` are sorted alphabetically, in `defaults` and in `tests`.
2. **Keep test cases minimal.** A field with the same value in all test cases of the file goes into `defaults`. A test case only contains its `test_name`, its `labels` and the fields that are not shared by all test cases.
3. **Avoid overrides.** Set a field either in `defaults` or in test cases, preferably not in both. If some test cases need a different value, or must not set the field, prefer removing it from `defaults` and setting it in each test case that needs it. For the four objects this applies to each key, not to the object as a whole. If a test case does override a field, its value takes precedence.
4. **Do not hardcode dataset paths.** Use a placeholder, see [Datasets](#datasets).

## Labels

A test case can carry any number of these labels:

| Label | Use |
|---|---|
| `minimal` | A short set for a quick check. |
| `base` | The default set: automated runs and evaluating a change. |
| `reference` | The configs used for reporting and decisions. |
| `power-applications` | The Power use-case workloads. |

`labels` follows rules 2 and 3 as a whole: if all test cases have the same labels, the list goes into `defaults`, otherwise into the test cases.

## Datasets

`dataset-path` is a placeholder of the form `${<NAME>_DATASET}`, never a path on a specific host. The same applies to any other option that points to dataset files.

> **TODO:** define the supported placeholders and how they are resolved.
