# serve-concurrency-loadgen-cpp

A standalone C++20 HTTP/1.1 streaming load generator and regression verifier for
OpenAI-compatible chat completions. It uses POSIX sockets on Linux and WinSock2
(`ws2_32`) on Windows. No third-party dependencies. [MIT license](LICENSE).

## Build and test

Use CMake 3.20+ and a C++20 compiler with thread support. All 17 CTest cases run
offline. The mock binds only to `127.0.0.1` on an OS-assigned port.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DLOADGEN_WERROR=ON
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_loadgen
```

With a Visual Studio generator use `build-release\Release\loadgen.exe` and
`build-release\Release\bench_loadgen.exe`. MinGW-w64 needs a C++20 toolchain
with working `std::thread` support.

Linux ASan and UBSan build with GCC or Clang

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLOADGEN_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

## Run

```sh
./build-release/loadgen --mock --chunked --delay-ms 5 -c 4 --json report.json
./build-release/loadgen --mock --tokens 32 -c 16 --batches 10 --json -
./build-release/loadgen --mock --fault mismatch
./build-release/loadgen --url http://127.0.0.1:8000/v1/chat/completions \
  --model example --prompt "Count to five." --max-tokens 64 -c 4 --timeout-ms 30000
```

Without `--url` the CLI uses its loopback mock. The default run sends one Solo
request, one Repeat-Solo request, then one batch of four simultaneous requests.
Each POST uses the same JSON body with `stream: true` and `temperature: 0`.
Use `-c 1..16` and `--batches N` to send **2 + C × N** requests. The client
retains the streams in memory until reporting. See `--help` for all options.

Supply a complete **plain HTTP** URL. Use only trusted connections, especially
with `--bearer-stdin`, which reads one authorization value from standard input.
There is no TLS, redirect following, compression, or retry. Host resolution
happens once before the run. Each stream gets a fresh TCP socket and one
deadline covering connect, send and receive.

The mock defaults to eight content events and Content-Length framing.
`--chunked` switches to chunked transfer encoding. `--fault repeat-mismatch`
alters Repeat-Solo. `--fault mismatch` and `--fault disconnect` affect the
first accepted batch connection. These examples are expected to exit with 1.

## Verification and measurements

A stream must have a complete HTTP body, valid SSE data, at least one nonempty
`choices[0].delta.content` string and a final `[DONE]`. The client supports
Content-Length, chunked transfers with trailers and close-delimited bodies.
Limits are 64 KiB of headers and trailers, 1 MiB per event and 64 MiB of body.

One observed token is one nonempty content delta. Servers can bundle model
tokens into a delta. The verifier compares decoded UTF-8 bytes **and event
boundaries** with Solo. It ignores timestamps, role-only deltas and usage frames.
A missing token, mismatch, timeout, malformed response or disconnect fails the run.

| Metric | Samples from complete batch streams |
| --- | --- |
| TTFT | Time from just before TCP connect to receipt of the first content event |
| TPOT | One value per stream with at least two tokens, (last − first) / (count − 1) |
| ITL | All consecutive token gaps pooled across streams |

The monotonic timestamp of the read completing an event defines its arrival.
Events completed by one read have a zero gap. P50 and P99 use exact nearest
rank on sorted samples, with no histogram or interpolation. Missing percentiles
are JSON `null`. Solo and Repeat-Solo are excluded from batch metrics.

`--json FILE` writes verdicts, zero-based first differences, errors, per-stream
nanosecond token offsets, and batch metrics in milliseconds. `--json -` sends
JSON to stdout and the summary to stderr. Reports omit prompts, authorization
values and generated text. Exit codes are **0** for pass, **1** for verification
failure, and **2** for invalid input, setup or output failure.

`bench_loadgen` warms up each C, then measures 32 batches of 32-token chunked
responses with no artificial delay. Rates divide completed requests or tokens by
the sum of batch wall times from synchronized release through worker joins.
Client overhead is mean client-thread CPU microseconds per attempted request,
including socket calls and parsing. It excludes mock-server CPU, worker creation
and blocked time. Windows thread CPU accounting can round short requests to zero.
