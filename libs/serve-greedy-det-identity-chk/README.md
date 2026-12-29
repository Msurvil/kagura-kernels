# serve-greedy-det-identity-chk

`serve-greedy-det-identity-chk` is a standalone C++20 verification harness for deterministic greedy inference responses. It has no runtime or build dependencies beyond the C++ standard library.

## What it checks

The `IdentityChecker` runs four gates in order.

- `SoloRepeat` compares two identical solo requests.
- `SoloVsBatchC4` compares four solo requests with one concurrent batch of four.
- `SoloAfterBatch` checks that a later solo request is isolated from the batch lifecycle.
- `LongPromptPrefill` repeats generation after a 64 KiB-class prompt prefill.

Each gate reports the first divergent token index, both token ids and text values, and a SHA-256 digest of its SSE transcript. `IdentityReport::to_json()` returns a compact structured report.

## HTTP and SSE parsing

`HttpResponseParser` accepts arbitrary HTTP/1.1 response chunks and validates the status line, headers, and `Content-Length`. `SseParser` accepts arbitrary TCP chunk splits, CRLF or LF line endings, comments, multi-line `data:` fields, and the `[DONE]` sentinel. Malformed fields and incomplete frames retain a diagnostic string.

## Fault injection

`FaultConfig` can independently inject batch-order perturbation, state leakage after a batch, or alternating floating-point jitter. The default engine is deterministic and runs entirely in process.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIDENTITY_CHK_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

Run the reproducible benchmark with `build-rel/identity_chk_bench`. It prints SSE parse throughput and total and average four-gate verification time. The `build-rel/serve_greedy_det_identity_chk` executable prints the compact report and accepts `--save-ref PATH` and `--compare-ref PATH`. Fault flags are available for exercising diagnostics.

## Latest benchmark

The values below were measured on the project build host with the Release benchmark. They are refreshed after each verification pass.

```
sse_parse_mb_s=449.779
four_gate_total_ms=56.8062
four_gate_avg_ms=0.284031
```

The project is distributed under the repository's MIT license.
