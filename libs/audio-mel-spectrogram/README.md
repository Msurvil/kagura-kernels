# audio-mel-spectrogram

MIT-licensed C++20 library for mono PCM to Log-Mel features. No external dependencies. Plans allocate their workspace at construction. Successful FFT, STFT, projection, batch and streaming calls allocate nothing.

## Use

With CMake 3.21 or newer, use `add_subdirectory(audio-mel-spectrogram)` and link your target to `audio_mel::audio_mel`.

```cpp
#include <audio_mel/audio_mel.hpp>
#include <span>
#include <vector>

std::vector<float> features(std::span<const float> pcm) {
    audio_mel::Config config;
    config.n_mels = 128;  // Default is 80.
    audio_mel::LogMelExtractor extractor(config);
    std::vector<float> output(extractor.output_size(pcm.size()));
    extractor.extract(pcm, output);
    return output;
}
```

Supply finite 16 kHz mono floats, typically in [-1, 1]. Reuse the extractor and output buffer for repeated calls. Use one plan per concurrent worker and keep input and output separate. Invalid dimensions and insufficient buffers throw exceptions.

For streaming, call `begin_stream(output)` with space for the whole clip, then `push(chunk)` for each chunk. The return value counts all raw log frames written so far. Keep the buffer alive and unchanged until `finish()` reflects the tail, normalizes all frames in place and returns the final frame count. Only a bounded window of PCM is retained. A late peak can change earlier normalized values.

## Signal conventions

- `FftPlan` takes doubles and supports powers of two from 64 to 4096. The packed radix-2 FFT returns unscaled bins 0 through N/2. `rfft_power_spectrum` returns squared magnitudes without doubling. Auto dispatch checks AVX2, FMA and OS support. Force `Backend::Scalar` or `Backend::AVX2` at construction. Unavailable backends throw.
- `StftPlan` applies a periodic Hann to one frame of 64–4096 samples. It pads on the right to the next power of two. **A 400-sample window uses a 512-point FFT** with 31.25 Hz spacing at 16 kHz. This follows Whisper-style framing and scaling but differs numerically from Whisper's native 400-point FFT.
- `MelFilterbank` uses Slaney spacing and area normalization by default. For conventional HTK triangles set `scale = MelScale::HTK` and `norm = MelNorm::None`. Each row stores a start bin and contiguous positive weights. At most two rows use any FFT bin. Empty rows project to zero.
- Defaults use a 400-sample window, 160-sample hop and reflected edges. Centered frames start at center zero. Their count is `floor(samples / hop)`, giving 3,000 frames for 30 seconds. `Framing::Valid` uses complete windows only. Output is frame-major at `frame * n_mels + mel`. Transpose for models expecting [mel, time].
- For each projected power, `x = log10(max(power, 1e-10))`. Output is `(max(x, clip_peak - 8) + 4) / 4`, where the peak spans all log values. Silence yields -1.5.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_audio_mel

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DAUDIO_MEL_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

The sanitizer option requires GCC or Clang. For Visual Studio, build with `--config Release` and run CTest with `-C Release`. Use `-DAUDIO_MEL_AVX2=OFF` to build only the scalar path.

## Measurements

Linux x86-64, GCC 13.3, Release `-O3`, one thread. Median of nine warm extractions of 30 seconds of seeded 16 kHz noise, excluding setup. Real-time factor (RTF) is elapsed time divided by audio duration. Results vary by machine.

| Window | Mels | Scalar ms | Scalar RTF | AVX2/FMA ms | AVX2/FMA RTF |
|---:|---:|---:|---:|---:|---:|
| 400 | 80  | 6.232 | 0.000208 | 4.086 | 0.000136 |
| 400 | 128 | 7.143 | 0.000238 | 5.209 | 0.000174 |
| 512 | 80  | 6.082 | 0.000203 | 4.105 | 0.000137 |
| 512 | 128 | 7.205 | 0.000240 | 5.249 | 0.000175 |
