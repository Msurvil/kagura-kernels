// SPDX-License-Identifier: MIT
#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace audio_mel {

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] bool avx2_available() noexcept;

// Unscaled forward real FFT for powers of two from 64 through 4096.
// Plans own scratch space and process one call at a time.
class FftPlan {
public:
    explicit FftPlan(std::size_t n, Backend backend = Backend::Auto);
    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] std::size_t bins() const noexcept { return n_ / 2 + 1; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }

    // Exact span lengths are size() and bins(). Both DC and Nyquist are included.
    void rfft(std::span<const double> input, std::span<std::complex<double>> output);
    // Squared complex magnitudes, without one-sided doubling or division by N.
    void rfft_power_spectrum(std::span<const double> input, std::span<double> power);

private:
    void transform(std::span<const double> input, std::size_t output_size);

    std::size_t n_;
    Backend backend_;
    std::vector<std::size_t> reversed_;
    std::vector<double> wr_, wi_, re_, im_;
};

// One periodic-Hann STFT frame. Padding is on the right, after windowing.
class StftPlan {
public:
    explicit StftPlan(std::size_t window_size, Backend backend = Backend::Auto);
    [[nodiscard]] std::size_t window_size() const noexcept { return window_.size(); }
    [[nodiscard]] std::size_t fft_size() const noexcept { return fft_.size(); }
    [[nodiscard]] std::size_t bins() const noexcept { return fft_.bins(); }
    [[nodiscard]] Backend backend() const noexcept { return fft_.backend(); }
    void spectrum(std::span<const float> frame, std::span<std::complex<double>> output);
    void power_spectrum(std::span<const float> frame, std::span<double> power);

private:
    void window_frame(std::span<const float> frame);
    FftPlan fft_;
    std::vector<double> window_, padded_;
};

enum class MelScale { Slaney, HTK };
enum class MelNorm { Slaney, None };
enum class Framing { Centered, Valid };

struct Config {
    std::size_t sample_rate = 16000;
    std::size_t n_fft = 400;  // Window length, padded to the next power of two.
    std::size_t hop = 160;  // Samples, from 1 through n_fft.
    std::size_t n_mels = 80;
    MelScale scale = MelScale::Slaney;
    MelNorm norm = MelNorm::Slaney;
    double f_min = 0.0;
    double f_max = 0.0;  // Zero selects Nyquist.
    Framing framing = Framing::Centered;
};

class MelFilterbank {
public:
    struct Row {
        std::size_t start;
        std::span<const double> weights;  // Empty for triangles between FFT bins.
    };

    explicit MelFilterbank(const Config& config = {});
    [[nodiscard]] std::size_t bins() const noexcept { return bins_; }
    [[nodiscard]] std::size_t rows() const noexcept { return offsets_.size() - 1; }
    [[nodiscard]] Row row(std::size_t mel) const;
    // Non-overlapping input and output, with bins() and rows() elements.
    void project(std::span<const double> power, std::span<double> energies) const;

private:
    std::size_t bins_;
    std::vector<std::size_t> starts_, offsets_;
    std::vector<double> weights_;
};

class LogMelExtractor {
public:
    explicit LogMelExtractor(const Config& config = {}, Backend backend = Backend::Auto);
    LogMelExtractor(const LogMelExtractor&) = delete;
    LogMelExtractor& operator=(const LogMelExtractor&) = delete;

    [[nodiscard]] Backend backend() const noexcept { return stft_.backend(); }
    // Centered uses reflected edges and samples / hop frames. Valid uses only
    // complete windows starting at multiples of hop.
    [[nodiscard]] std::size_t frame_count(std::size_t samples) const noexcept;
    // Number of floats, not bytes.
    [[nodiscard]] std::size_t output_size(std::size_t samples) const;

    // Frame-major output. PCM and output must not overlap.
    void extract(std::span<const float> pcm, std::span<float> output);

    // Keep output alive and separate from PCM until finish(). Starting a new
    // stream discards the old one. Output capacity may exceed the final size.
    // push() returns cumulative raw log10 frames. finish() normalizes them in place
    // using the whole clip's peak and returns the final frame count.
    void begin_stream(std::span<float> output) noexcept;
    std::size_t push(std::span<const float> pcm);
    std::size_t finish();

private:
    void emit_frame();

    Config config_;
    StftPlan stft_;
    MelFilterbank bank_;
    std::vector<double> power_, energies_;
    std::vector<float> ring_, frame_;
    std::span<float> output_;
    std::size_t samples_ = 0, frames_ = 0;
    bool streaming_ = false;
};

}  // namespace audio_mel
