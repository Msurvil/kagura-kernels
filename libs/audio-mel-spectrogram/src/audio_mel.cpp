// SPDX-License-Identifier: MIT
#include <audio_mel/audio_mel.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace audio_mel {
namespace {

std::size_t padded_size(std::size_t n) {
    if (n < 64 || n > 4096) {
        throw std::invalid_argument("window length must be in [64, 4096]");
    }
    return std::bit_ceil(n);
}

double hz_to_mel(double hz, MelScale scale) {
    if (scale == MelScale::HTK) {
        return 2595.0 * std::log10(1.0 + hz / 700.0);
    }
    if (hz < 1000.0) {
        return hz * 3.0 / 200.0;
    }
    return 15.0 + 27.0 * std::log(hz / 1000.0) / std::log(6.4);
}

double mel_to_hz(double mel, MelScale scale) {
    if (scale == MelScale::HTK) {
        return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }
    if (mel < 15.0) {
        return mel * 200.0 / 3.0;
    }
    return 1000.0 * std::exp((mel - 15.0) * std::log(6.4) / 27.0);
}

}  // namespace

StftPlan::StftPlan(std::size_t window_size, Backend backend)
    : fft_(padded_size(window_size), backend), window_(window_size), padded_(fft_.size()) {
    const double step = 2.0 * std::numbers::pi / static_cast<double>(window_size);
    for (std::size_t i = 0; i < window_size; ++i) {
        window_[i] = 0.5 - 0.5 * std::cos(step * static_cast<double>(i));
    }
}

void StftPlan::window_frame(std::span<const float> frame) {
    if (frame.size() != window_size()) {
        throw std::invalid_argument("wrong STFT frame length");
    }
    // The tail of padded_ remains zero throughout the life of the plan.
    for (std::size_t i = 0; i < frame.size(); ++i) {
        padded_[i] = frame[i] * window_[i];
    }
}

void StftPlan::spectrum(std::span<const float> frame, std::span<std::complex<double>> output) {
    window_frame(frame);
    fft_.rfft(padded_, output);
}

void StftPlan::power_spectrum(std::span<const float> frame, std::span<double> power) {
    window_frame(frame);
    fft_.rfft_power_spectrum(padded_, power);
}

MelFilterbank::MelFilterbank(const Config& config) {
    const auto n = padded_size(config.n_fft);
    bins_ = n / 2 + 1;
    const double nyquist = static_cast<double>(config.sample_rate) * 0.5;
    const double low = config.f_min;
    const double high = config.f_max == 0.0 ? nyquist : config.f_max;
    if (!(low >= 0.0 && low < high && high <= nyquist) ||
        config.n_mels == 0 || config.n_mels >= offsets_.max_size()) {
        throw std::invalid_argument("invalid Mel band count or frequency range");
    }

    const auto count = config.n_mels;
    const double first = hz_to_mel(low, config.scale);
    const double step = (hz_to_mel(high, config.scale) - first) / static_cast<double>(count + 1);
    const double bin_hz = static_cast<double>(config.sample_rate) / static_cast<double>(n);
    starts_.reserve(count);
    offsets_.reserve(count + 1);
    offsets_.push_back(0);
    weights_.reserve(2 * bins_);

    // Adjacent triangles share two edges. Each FFT bin contributes to at most two rows.
    double left = low, center = mel_to_hz(first + step, config.scale);
    std::size_t start = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double right = i + 1 == count ? high :
            mel_to_hz(first + step * static_cast<double>(i + 2), config.scale);
        if (!(left < center && center < right)) {
            throw std::invalid_argument("Mel edges are too close to distinguish");
        }
        while (start < bins_ && static_cast<double>(start) * bin_hz <= left) {
            ++start;
        }
        starts_.push_back(start);
        const double norm = config.norm == MelNorm::Slaney ? 2.0 / (right - left) : 1.0;
        for (std::size_t k = start; k < bins_; ++k) {
            const double hz = static_cast<double>(k) * bin_hz;
            if (hz >= right) {
                break;
            }
            const double slope = std::min((hz - left) / (center - left),
                                          (right - hz) / (right - center));
            weights_.push_back(norm * slope);
        }
        offsets_.push_back(weights_.size());
        left = center;
        center = right;
    }
}

MelFilterbank::Row MelFilterbank::row(std::size_t mel) const {
    if (mel >= rows()) {
        throw std::out_of_range("Mel row out of range");
    }
    return {starts_[mel], std::span(weights_).subspan(offsets_[mel], offsets_[mel + 1] - offsets_[mel])};
}

void MelFilterbank::project(std::span<const double> power, std::span<double> energies) const {
    if (power.size() != bins_ || energies.size() != rows()) {
        throw std::invalid_argument("wrong filterbank input or output length");
    }
    for (std::size_t i = 0; i < rows(); ++i) {
        double sum = 0.0;
        auto k = starts_[i];
        for (auto j = offsets_[i]; j < offsets_[i + 1]; ++j) {
            sum += weights_[j] * power[k++];
        }
        energies[i] = sum;
    }
}

LogMelExtractor::LogMelExtractor(const Config& config, Backend backend)
    : config_(config), stft_(config.n_fft, backend), bank_(config), power_(stft_.bins()),
      energies_(bank_.rows()), ring_(2 * config.n_fft), frame_(config.n_fft) {
    if (!config.hop || config.hop > config.n_fft) {
        throw std::invalid_argument("hop must be in [1, window length]");
    }
}

std::size_t LogMelExtractor::frame_count(std::size_t samples) const noexcept {
    if (config_.framing == Framing::Centered) {
        return samples / config_.hop;
    }
    return samples < config_.n_fft ? 0 : 1 + (samples - config_.n_fft) / config_.hop;
}

std::size_t LogMelExtractor::output_size(std::size_t samples) const {
    const auto count = frame_count(samples);
    if (count > std::numeric_limits<std::size_t>::max() / config_.n_mels) {
        throw std::length_error("Log-Mel output size overflow");
    }
    return count * config_.n_mels;
}

void LogMelExtractor::extract(std::span<const float> pcm, std::span<float> output) {
    if (output.size() < output_size(pcm.size())) {
        throw std::invalid_argument("Log-Mel output too small");
    }
    begin_stream(output);
    push(pcm);
    finish();
}

void LogMelExtractor::begin_stream(std::span<float> output) noexcept {
    output_ = output;
    samples_ = frames_ = 0;
    streaming_ = true;
}

std::size_t LogMelExtractor::push(std::span<const float> pcm) {
    if (!streaming_) {
        throw std::logic_error("call begin_stream before push");
    }
    // Leave room for reflected indices, and reject the entire chunk before writing.
    if (pcm.size() > std::numeric_limits<std::size_t>::max() / 2 - samples_) {
        throw std::length_error("stream too long");
    }
    if (output_.size() < output_size(samples_ + pcm.size())) {
        throw std::invalid_argument("Log-Mel output too small");
    }
    // Center zero needs sample n/2 to reflect the left edge. Also wait for
    // a complete hop so that any frame emitted here survives the final trim.
    const auto lookahead = config_.framing == Framing::Centered
        ? std::max(config_.hop, config_.n_fft / 2 + 1) : config_.n_fft;
    while (!pcm.empty()) {
        const auto needed = frames_ * config_.hop + lookahead;
        const auto pos = samples_ % ring_.size();
        const auto count = std::min({pcm.size(), needed - samples_, ring_.size() - pos});
        std::copy_n(pcm.data(), count, ring_.data() + pos);
        samples_ += count;
        pcm = pcm.subspan(count);
        if (samples_ == needed) {
            emit_frame();
        }
    }
    return frames_;
}

void LogMelExtractor::emit_frame() {
    const auto n = config_.n_fft;
    const auto anchor = frames_ * config_.hop;
    const auto left = config_.framing == Framing::Centered ? n / 2 : 0;
    std::span<const float> frame = frame_;
    if (anchor >= left && anchor - left + n <= samples_) {
        const auto start = (anchor - left) % ring_.size();
        if (start + n <= ring_.size()) {
            frame = std::span(ring_).subspan(start, n);
        } else {
            const auto first = ring_.size() - start;
            std::copy_n(ring_.data() + start, first, frame_.data());
            std::copy_n(ring_.data(), n - first, frame_.data() + first);
        }
    } else {
        // Reflect without repeating endpoints, even for clips shorter than half a window.
        const auto period = samples_ > 1 ? 2 * (samples_ - 1) : 1;
        for (std::size_t j = 0; j < n; ++j) {
            const auto distance = anchor + j < left ? left - (anchor + j) : anchor + j - left;
            const auto pos = distance % period;
            const auto index = pos < samples_ ? pos : period - pos;
            frame_[j] = ring_[index % ring_.size()];
        }
    }

    stft_.power_spectrum(frame, power_);
    bank_.project(power_, energies_);
    auto output = output_.subspan(frames_ * config_.n_mels, config_.n_mels);
    for (std::size_t i = 0; i < config_.n_mels; ++i) {
        output[i] = static_cast<float>(std::log10(std::max(energies_[i], 1e-10)));
    }
    ++frames_;
}

std::size_t LogMelExtractor::finish() {
    if (!streaming_) {
        throw std::logic_error("call begin_stream before finish");
    }
    const auto total = frame_count(samples_);
    while (frames_ < total) {
        emit_frame();
    }
    auto written = output_.first(frames_ * config_.n_mels);
    if (!written.empty()) {
        const float floor = *std::max_element(written.begin(), written.end()) - 8.0f;
        for (auto& value : written) {
            value = (std::max(value, floor) + 4.0f) * 0.25f;
        }
    }
    output_ = {};
    streaming_ = false;
    return frames_;
}

}  // namespace audio_mel
