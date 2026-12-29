// SPDX-License-Identifier: MIT
#include <audio_mel/audio_mel.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

std::size_t allocation_count() noexcept;

namespace {

using namespace audio_mel;
using Complex = std::complex<double>;
constexpr double tau = 2.0 * std::numbers::pi;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class Exception = std::invalid_argument, class F>
void expect_throw(F f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

template<class T>
std::vector<T> noise(std::size_t count) {
    std::mt19937 rng(117);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<T> data(count);
    for (auto& x : data) {
        x = static_cast<T>(uniform(rng));
    }
    return data;
}

template<class F>
void each_backend(F f) {
    f(Backend::Scalar);
    if (avx2_available()) {
        f(Backend::AVX2);
    }
}

// Direct sum with independently evaluated exp(-2 pi i k t / N).
std::vector<Complex> dft(std::span<const double> input) {
    std::vector<Complex> result(input.size() / 2 + 1);
    for (std::size_t k = 0; k < result.size(); ++k) {
        for (std::size_t t = 0; t < input.size(); ++t) {
            const double phase = -tau * static_cast<double>(k * t) / static_cast<double>(input.size());
            result[k] += input[t] * Complex(std::cos(phase), std::sin(phase));
        }
    }
    return result;
}

void test_fft() {
    double worst = 0;
    for (std::size_t n = 64; n <= 4096; n *= 2) {
        const auto input = noise<double>(n);
        const auto reference = dft(input);
        each_backend([&](Backend backend) {
            FftPlan plan(n, backend);
            CHECK(plan.backend() == backend);
            std::vector<Complex> spectrum(plan.bins());
            plan.rfft(input, spectrum);
            for (std::size_t k = 0; k < spectrum.size(); ++k) {
                const double error = std::abs(spectrum[k] - reference[k]);
                CHECK(error < 1e-5);
                worst = std::max(worst, error);
            }
        });
    }
    std::cout << "max DFT error = " << worst << '\n';
}

void test_power() {
    each_backend([](Backend backend) {
        for (std::size_t n = 64; n <= 4096; n *= 2) {
            FftPlan plan(n, backend);
            auto input = noise<double>(n);
            std::vector<double> power(plan.bins());
            std::vector<Complex> spectrum(plan.bins());
            plan.rfft(input, spectrum);
            plan.rfft_power_spectrum(input, power);
            CHECK(spectrum.front().imag() == 0 && spectrum.back().imag() == 0);
            double sum = 0;
            for (std::size_t k = 0; k < power.size(); ++k) {
                CHECK(std::abs(power[k] - std::norm(spectrum[k])) < 1e-9);
                sum += power[k] * (k == 0 || k == n / 2 ? 1 : 2);
            }
            const double energy = std::inner_product(input.begin(), input.end(), input.begin(), 0.0);
            CHECK(std::abs(sum / static_cast<double>(n) - energy) < 1e-11 * energy);

            for (std::size_t i = 0; i < n; ++i) {
                input[i] = (i % 2 == 0) ? 3.0 : 1.0;
            }
            plan.rfft_power_spectrum(input, power);
            const double n2 = static_cast<double>(n * n);
            CHECK(power.front() == 4 * n2 && power.back() == n2);
            CHECK(std::accumulate(power.begin() + 1, power.end() - 1, 0.0) == 0);
        }
    });
}

// The absolute Mel units cancel when interpolating. Use natural log units for
// HTK and the equivalent piecewise expression in units of 1 kHz for Slaney.
double mel_coordinate(double hz, MelScale scale) {
    if (scale == MelScale::HTK) {
        return std::log1p(hz / 700);
    }
    return hz <= 1000 ? hz / 1000 : 1 + std::log(hz / 1000) * (1.8 / std::log(6.4));
}

double edge(const Config& c, std::size_t i) {
    const double low = mel_coordinate(c.f_min, c.scale);
    const double nyquist = static_cast<double>(c.sample_rate) * 0.5;
    const double high = mel_coordinate(c.f_max == 0 ? nyquist : c.f_max, c.scale);
    const double ratio = static_cast<double>(i) / static_cast<double>(c.n_mels + 1);
    const double x = std::lerp(low, high, ratio);
    if (c.scale == MelScale::HTK) {
        return 700 * std::expm1(x);
    }
    return 1000 * (x <= 1 ? x : std::pow(6.4, (x - 1) / 1.8));
}

void test_mel() {
    for (auto scale : {MelScale::Slaney, MelScale::HTK}) {
        for (auto norm : {MelNorm::None, MelNorm::Slaney}) {
            for (auto window : {64u, 400u, 512u, 4096u}) {
                Config c;
                c.scale = scale;
                c.norm = norm;
                c.n_fft = window;
                c.n_mels = 128;
                if (window == 4096) {
                    c.sample_rate = 44100;
                    c.f_min = 85;
                    c.f_max = 16110;
                }
                MelFilterbank bank(c);
                CHECK(bank.rows() == c.n_mels);
                auto power = noise<double>(bank.bins());
                for (auto& x : power) {
                    x *= x;
                }
                std::vector<double> result(c.n_mels);
                bank.project(power, result);
                std::size_t nonzero = 0, empty = 0;
                for (std::size_t i = 0; i < c.n_mels; ++i) {
                    const auto [start, weights] = bank.row(i);
                    CHECK(start + weights.size() <= bank.bins());
                    nonzero += weights.size();
                    empty += weights.empty() ? 1u : 0u;
                    for (double value : weights) {
                        CHECK(value > 0);
                    }
                    const double a = edge(c, i), b = edge(c, i + 1), d = edge(c, i + 2);
                    double sum = 0;
                    for (std::size_t k = 0; k < bank.bins(); ++k) {
                        const double f = static_cast<double>(c.sample_rate * k)
                                       / static_cast<double>(2 * (bank.bins() - 1));
                        double expected = std::max(0.0, f <= b ? (f - a) / (b - a) : (d - f) / (d - b));
                        if (norm == MelNorm::Slaney) {
                            expected *= 2 / (d - a);
                        }
                        const double actual = k >= start && k - start < weights.size() ? weights[k - start] : 0;
                        CHECK(std::abs(expected - actual) < 1e-12);
                        sum += expected * power[k];
                    }
                    CHECK(std::abs(sum - result[i]) < 1e-11);
                }
                CHECK(nonzero <= 2 * bank.bins());
                if (window == 64) {
                    CHECK(empty > 0);
                }
            }
        }
    }
}

template<class T>
std::size_t peak_bin(const std::vector<T>& values) {
    return static_cast<std::size_t>(std::max_element(values.begin(), values.end()) - values.begin());
}

void test_tones() {
    for (auto n : {400u, 512u}) {
        StftPlan stft(n);
        CHECK(stft.fft_size() == 512 && stft.bins() == 257);
        for (double frequency : {440.0, 1000.0, 4000.0}) {
            std::vector<float> pcm(n);
            std::vector<double> windowed(512), power(stft.bins());
            std::vector<Complex> spectrum(stft.bins());
            for (std::size_t i = 0; i < n; ++i) {
                const double t = static_cast<double>(i);
                pcm[i] = static_cast<float>(std::sin(tau * frequency * t / 16000));
                windowed[i] = pcm[i] * std::pow(std::sin(std::numbers::pi * t / n), 2);
            }
            const auto reference = dft(windowed);
            stft.spectrum(pcm, spectrum);
            stft.power_spectrum(pcm, power);
            for (std::size_t k = 0; k < spectrum.size(); ++k) {
                CHECK(std::abs(spectrum[k] - reference[k]) < 1e-8);
                CHECK(std::abs(power[k] - std::norm(reference[k])) < 1e-7);
            }
            CHECK(peak_bin(power) == static_cast<std::size_t>(std::round(frequency * 512 / 16000)));
            for (auto scale : {MelScale::Slaney, MelScale::HTK}) {
                for (auto bands : {80u, 128u}) {
                    Config c;
                    c.n_fft = n;
                    c.scale = scale;
                    c.n_mels = bands;
                    MelFilterbank bank(c);
                    std::vector<double> projected(bands);
                    bank.project(power, projected);
                    const double target = (bands + 1) * mel_coordinate(frequency, scale)
                                        / mel_coordinate(8000, scale) - 1;
                    CHECK(std::abs(static_cast<double>(peak_bin(projected)) - target) <= 1.0);
                }
            }
        }
    }
}

// Frame the entire clip directly, including repeated reflection for tiny clips.
std::vector<float> reference_log_mel(const Config& c, std::span<const float> pcm) {
    const bool centered = c.framing == Framing::Centered;
    const auto count = centered ? pcm.size() / c.hop :
        (pcm.size() < c.n_fft ? 0 : (pcm.size() - c.n_fft) / c.hop + 1);
    std::vector<float> output(count * c.n_mels);
    if (count == 0) {
        return output;
    }
    StftPlan stft(c.n_fft, Backend::Scalar);
    MelFilterbank bank(c);
    std::vector<float> frame(c.n_fft);
    std::vector<double> power(stft.bins()), projected(c.n_mels);
    const auto last = static_cast<std::int64_t>(pcm.size() - 1);
    for (std::size_t t = 0; t < count; ++t) {
        for (std::size_t j = 0; j < c.n_fft; ++j) {
            auto i = static_cast<std::int64_t>(t * c.hop + j);
            if (centered) {
                i -= static_cast<std::int64_t>(c.n_fft / 2);
            }
            if (!last) {
                i = 0;
            }
            while (i < 0 || i > last) {
                i = i < 0 ? -i : 2 * last - i;
            }
            frame[j] = pcm[static_cast<std::size_t>(i)];
        }
        stft.power_spectrum(frame, power);
        bank.project(power, projected);
        for (std::size_t j = 0; j < c.n_mels; ++j) {
            output[t * c.n_mels + j] = static_cast<float>(std::log10(std::max(1e-10, projected[j])));
        }
    }
    const double peak = *std::max_element(output.begin(), output.end());
    for (auto& value : output) {
        value = static_cast<float>(1 + 0.25 * std::max(peak - 8, static_cast<double>(value)));
    }
    return output;
}

void test_log_mel() {
    LogMelExtractor extractor;
    CHECK(extractor.frame_count(480000) == 3000);
    CHECK(extractor.output_size(480000) == 240000);
    std::vector<float> pcm(3200, 0.0f), output(extractor.output_size(pcm.size()));
    extractor.extract(pcm, output);
    for (float value : output) {
        CHECK(std::isfinite(value) && value == -1.5f);
    }
    // A loud final chunk must retroactively raise the floor of the silent prefix.
    pcm[2980] = 1.0f;
    extractor.begin_stream(output);
    CHECK(extractor.push(std::span(pcm).first(1600)) > 0);
    CHECK(output[0] == -10.0f);
    extractor.push(std::span(pcm).subspan(1600));
    CHECK(extractor.finish() == 20);
    CHECK(output[0] > -1.5f);
    CHECK(std::abs(*std::max_element(output.begin(), output.end()) - output[0] - 2) < 1e-6);
    const auto reference = reference_log_mel({}, pcm);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        CHECK(std::abs(reference[i] - output[i]) < 1e-6f);
    }
}

void test_parity() {
    CHECK(FftPlan(64).backend() == (avx2_available() ? Backend::AVX2 : Backend::Scalar));
    if (!avx2_available()) {
        expect_throw([] { FftPlan plan(64, Backend::AVX2); });
        std::cout << "AVX2/FMA unavailable, tested scalar dispatch\n";
        return;
    }
    auto pcm = noise<float>(32023);
    std::fill_n(pcm.begin(), 4000, 0.0f);
    float worst = 0;
    for (auto n : {400u, 512u}) {
        for (auto bands : {80u, 128u}) {
            for (auto scale : {MelScale::Slaney, MelScale::HTK}) {
                Config c;
                c.n_fft = n;
                c.n_mels = bands;
                c.scale = scale;
                LogMelExtractor scalar(c, Backend::Scalar), avx(c, Backend::AVX2);
                std::vector<float> a(scalar.output_size(pcm.size())), b(a.size());
                scalar.extract(pcm, a);
                avx.extract(pcm, b);
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const float error = std::abs(a[i] - b[i]);
                    CHECK(error < 1e-5f);
                    worst = std::max(worst, error);
                }
            }
        }
    }
    std::cout << "max scalar vs AVX2/FMA Log-Mel error = " << worst << '\n';
}

void test_stream() {
    const auto input = noise<float>(9523);
    constexpr std::array<std::size_t, 8> chunks{1, 159, 3, 4087, 10, 77, 160, 211};
    for (auto framing : {Framing::Centered, Framing::Valid}) {
        for (auto n : {65u, 400u, 512u}) {
            Config c;
            c.n_fft = n;
            c.hop = n == 65 ? 1 : 160;
            c.framing = framing;
            c.n_mels = n == 512 ? 128 : 80;
            for (auto hop : {c.hop, c.n_fft}) {
                c.hop = hop;
                LogMelExtractor extractor(c);
                for (auto length : {0u, 1u, 7u, 159u, 160u, 199u, 200u, 401u, 9523u}) {
                    const auto pcm = std::span(input).first(length);
                    const auto reference = reference_log_mel(c, pcm);
                    std::vector<float> batch(extractor.output_size(length));
                    CHECK(batch.size() == reference.size());
                    extractor.extract(pcm, batch);
                    for (std::size_t i = 0; i < reference.size(); ++i) {
                        CHECK(std::abs(reference[i] - batch[i]) < 1e-6f);
                    }
                    std::vector<float> stream(batch.size() + 1, 123.0f);
                    extractor.begin_stream(stream);
                    CHECK(extractor.push({}) == 0);
                    std::size_t pos = 0, frames = 0, chunk = 0;
                    while (pos < length) {
                        const auto take = std::min(length - pos, chunks[chunk++ % chunks.size()]);
                        const auto written = extractor.push(pcm.subspan(pos, take));
                        pos += take;
                        CHECK(written >= frames && written <= extractor.frame_count(pos));
                        frames = written;
                    }
                    CHECK(extractor.finish() == extractor.frame_count(length));
                    CHECK(stream.back() == 123.0f);
                    CHECK(std::equal(batch.begin(), batch.end(), stream.begin()));
                }
            }
        }
    }
}

void test_allocation() {
    each_backend([](Backend backend) {
        const auto pcm = noise<float>(16000);
        const auto input = noise<double>(512);
        const auto initial = allocation_count();
        FftPlan fft(512, backend);
        std::vector<Complex> spectrum(fft.bins());
        LogMelExtractor extractor({}, backend);
        std::vector<float> output(extractor.output_size(pcm.size()));
        const auto before = allocation_count();
        CHECK(before > initial);  // Confirm the counter observes setup allocations.
        fft.rfft(input, spectrum);
        extractor.extract(pcm, output);
        extractor.begin_stream(output);
        for (const auto& sample : pcm) {
            extractor.push({&sample, 1});
        }
        extractor.finish();
        CHECK(allocation_count() == before);
    });
}

void test_validation() {
    for (auto n : {0u, 32u, 65u, 400u, 8192u}) {
        expect_throw([=] { FftPlan plan(n); });
    }
    FftPlan plan(64);
    std::array<double, 64> input{};
    std::array<double, 33> power{};
    expect_throw([&] { plan.rfft_power_spectrum({}, power); });
    expect_throw([&] { plan.rfft_power_spectrum(input, {}); });
    expect_throw([] { StftPlan stft(4097); });
    expect_throw([] { LogMelExtractor extractor({.hop = 0}); });
    expect_throw([] { LogMelExtractor extractor({.hop = 401}); });
    expect_throw([] { MelFilterbank bank({.sample_rate = 0}); });
    expect_throw([] { MelFilterbank bank({.n_mels = 0}); });
    expect_throw([] { MelFilterbank bank({.f_min = 99, .f_max = 50}); });
    expect_throw([] { MelFilterbank bank({.f_max = 9000}); });
    expect_throw([] { MelFilterbank bank({.f_min = std::numeric_limits<double>::quiet_NaN()}); });
    MelFilterbank bank;
    expect_throw<std::out_of_range>([&] { (void)bank.row(bank.rows()); });
    expect_throw([&] { bank.project({}, {}); });

    LogMelExtractor extractor({.hop = 1});
    expect_throw<std::length_error>([&] {
        (void)extractor.output_size(std::numeric_limits<std::size_t>::max());
    });
    expect_throw<std::logic_error>([&] { extractor.push({}); });
    expect_throw<std::logic_error>([&] { extractor.finish(); });
    std::array<float, 80> output{};
    std::array<float, 2> pcm{};
    expect_throw([&] { extractor.extract(pcm, output); });
    extractor.begin_stream(output);
    expect_throw([&] { extractor.push(pcm); });
    extractor.push(std::span(pcm).first(1));
    CHECK(extractor.finish() == 1);
    expect_throw<std::logic_error>([&] { extractor.finish(); });
}

}  // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"fft", test_fft}, {"power", test_power}, {"mel", test_mel}, {"tones", test_tones},
        {"log_mel", test_log_mel}, {"parity", test_parity}, {"stream", test_stream},
        {"allocation", test_allocation}, {"validation", test_validation}
    };
    try {
        for (const auto& test : tests) {
            if (argc == 1 || (argc == 2 && argv[1] == test.name)) {
                test.run();
                if (argc == 2) {
                    return 0;
                }
            }
        }
        return argc == 1 ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
