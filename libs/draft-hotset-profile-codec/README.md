# Draft hotset profile codec

`draft-hotset-profile-codec` is a standalone C++20 library for collecting per-layer
expert routing frequency and gate-weight mass. It applies half-life exponential
decay at a configurable token interval and writes compact warm-start profiles in
the versioned `HSP1` binary format. The implementation has no runtime
dependencies outside the C++ standard library and is released under the existing MIT license.

## Build

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel --output-on-failure
```

The project also builds with `-fsanitize=address,undefined` in `build-asan`.
The repository's build-slot wrapper should be used for each build and test
command when multiple projects share a host.

## API

Include `hsp/hotset_profile.hpp` and construct a profile with layer count, expert
count, half-life in tokens, and `decay_every_n_tokens`. `update(layer, expert,
gate_weight)` increments frequency and gate mass without allocating. Call
`advance_tokens` for time with no route and `merge(other, domain_weight)` to add
another run with an explicit domain weight. Merges require identical dimensions
and decay settings and preserve the source values in floating point.

`compute_warm_plan(slots_per_layer)` returns deterministic expert ids per layer.
Experts are ordered by decayed frequency, then gate mass, then id. The
`compare_profiles` helper reports per-layer warm-plan Jaccard overlap, cosine
similarity over frequency and mass, and the replay hit-rate difference of the
second plan relative to the first.

## HSP1 format

The codec writes a little-endian header containing the magic `HSP1`, version,
layer and expert dimensions, token total, half-life, decay interval, quantization
width, and top-K count. Each layer has a frequency and mass scale followed by
16-bit quantized arrays and a precomputed top-16 warm plan. A CRC32C protects the
header and a second CRC32C protects the payload. Decode rejects bad magic,
versions, dimensions, lengths, truncation, and either checksum failure.

Round-tripping encoded bytes through `decode` and `encode` is byte exact. Values
are intentionally quantized in the file, while online updates and profile merges
remain full precision.

## Benchmark

`hotset_codec_bench` uses a fixed xorshift route stream with 16 layers, 128
experts, one million updates, and a 100,000-event replay. A Release run on the
reference host reported the following values. Timing varies with CPU frequency.

```
events 1000000
update throughput Mevents/s 228.120
encode us 154.670
decode us 113.690
file size bytes 9528
replay warm-start hit rate 6.188%
```
