# draft-sparse-gumbel-top64

`draft-sparse-gumbel-top64` is a standalone C++20 library for deterministic sparse Gumbel sampling and compact probability packets. It has no runtime dependencies and keeps the sampler hot path allocation-free.

## Features

- Counter-based SplitMix64 uniforms and `-log(-log(u))` Gumbel noise
- Scalar reference Gumbel-Max and Gumbel-Top-K without replacement
- Runtime-dispatched AVX2 score addition with scalar fallback
- Fixed-size Top-K working storage with deterministic score and ID tie-breaking
- `GT64` packets with sorted delta-varint vocabulary IDs, FP16 probabilities, FP32 tail mass, temperature, seed, and CRC32C
- IEEE FP16 conversion implemented locally with `std::bit_cast`
- Portable Linux and Windows C++20 source

## Building and testing

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The test suite contains eight focused CTest programs covering deterministic SplitMix64 vectors, 200,000-draw TVD, scalar and AVX2 parity, Top-64 uniqueness, packet round trips, CRC rejection, FP16 boundaries, zero sampler allocations, and invalid input handling.

## API outline

Include `draft_sparse_gumbel_top64/gumbel_top64.hpp` and use the `draft_sparse_gumbel_top64` namespace. `sample_gumbel_max` samples one vocabulary ID. `sample_gumbel_top_k` returns IDs and scores in descending Gumbel score order. The `*_scalar` entry points provide the exact reference implementation. `make_probability_packet` selects the largest probabilities, quantizes those entries to FP16, and sets the FP32 tail as the complement of the decoded FP16 sum. `encode_packet` and `decode_packet` perform the wire conversion and CRC32C validation.

The packet header is 28 bytes. It contains the `GT64` magic, version, entry count, payload length, tail mass, temperature, and RNG seed. Each sorted entry stores a delta-varint ID and a little-endian FP16 probability. A little-endian CRC32C covers the header and payload. Typical 64-entry packets are about 280 to 300 bytes for a 131K vocabulary.

## License

This project is released under the MIT license in `LICENSE`.

## Release benchmark

The benchmark command is `./build-rel/gumbel_top64_bench`. It performs 2,000 operations on a 131,072-entry distribution. One measured run on the development host produced:

| Metric | Result |
| --- | ---: |
| AVX2 dispatch | true |
| Gumbel-Max sampling | 111.703 samples/sec, 8952.312 us/token |
| Packet encoding | 453706.922 packets/sec, 2.204 us/token |
| Packet decoding | 470650.140 packets/sec, 2.125 us/token |
| Packet size | 287 bytes/token |
| Dense FP32 size | 524288 bytes/token |
| Bandwidth reduction | 1826.787x |

Sampling throughput depends on vocabulary size and the host math library. The benchmark prints fresh measurements for the current machine.
