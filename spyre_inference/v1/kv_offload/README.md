# Spyre KV-cache registration

This is the SI-02 registration boundary for `SpyreOffloadingConnector`, loaded
through vLLM's `kv_connector_module_path`. It is not a complete serving backend:
a concrete spec/transfer worker and MRV2 connector integration are still required.
MRV2's existing KV-transfer rejection remains in place.

## Registration contract

`spyre_dense_to_canonical` returns two separate objects:

- `CanonicalKVCaches`: typed flattened views and ordered per-layer K/V references
  for upstream bookkeeping. `mapping=None` does not certify portability across
  parallelism configurations. These views must never feed raw-pointer resolution.
- `SpyrePhysicalCaches`: original full rank-four allocations, explicit layout
  identities, independently checked K/V page geometry and canonical-to-cache
  indices. Complete physical-pair aliases reuse entries, even when wrapped in
  different Python tuples or full-allocation views.

The adapter checks the backend's device layout, byte extent and composite-address
metadata before binding either field to a transfer worker. Logical spec sizes
remain bookkeeping sizes; physical transfer lengths come from the checked device
image. The pinned backend exposes metadata readers but no standalone native
page-validation API, so `inspect_page_geometry` preflights the narrow unpadded
fp16 contract. The native copier must still validate every transfer.

Supported initially: one device-resident full-attention cache group, fp16 with
stick-aligned heads, one kernel page per manager block, one manager block per
offload chunk, TP-only parallelism and single-chunk allocations. Partial/swapped
K/V aliases, overlapping allocations, padded specs, FP8, unknown layouts and
other group/chunk mappings fail before worker initialization. The current
attention implementation is explicitly head-major; the pure adapter can also
represent token-major caches, but the connector does not infer a backend from
a shape or default an unknown implementation to token-major.

## vLLM 0.34 handoff

The configured spec must subclass `SpyreOffloadingSpec`. Registration calls
`bind_physical_caches(physical)` before inherited `_init_worker(canonical)`;
`get_worker` must return a `SpyreOffloadingWorker`. These are interfaces, not a
second scheduling policy, directory, pool manager or daemon client.

vLLM 0.34 ordinarily resolves `GPULoadStoreSpec` into `DevicePointers` using
`data_ptr + block_id * stride`. That is not the Spyre physical-copy contract.
The connector therefore adapts transfer submission and preemption flushing to
`submit_store_blocks` / `submit_load_blocks`, retaining the original block IDs
and the bound physical caches. Pointer-based submission is explicitly rejected.
Deferred stores, synchronous-load waits, completion/failure metadata and shutdown
retain upstream semantics. Scheduler behavior is unchanged.

## Validation boundary

CPU tests cover canonical/physical separation, aliases, both fields, native
metadata preflight with test doubles, actual connector construction, transfer
submission and inherited completion hooks. The stock vLLM 0.34 registration path
still rejects the dense pair at `group_kernel_blocks` (`tuple.shape`); the
comparison isolates canonical-mapping discovery from that representation check.

The local rebase was checked against vLLM v0.34.0 source
(`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`) using an isolated CPU container with
PyTorch 2.13.0+cpu, plus the type declarations from the pinned torch-spyre
`8308ccb0b96f2f12247d5bd1c67252a97212d443`. That is API-level evidence, **not**
qualification of the pinned PyTorch 2.14.1 runtime or real-card registration/DMA.
The successful m4-marvell image runs predate this upstream port and are not
substitutes for its serving tests.
