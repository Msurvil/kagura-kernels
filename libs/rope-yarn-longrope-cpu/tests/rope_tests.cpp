// SPDX-License-Identifier: MIT
#include <rope/rope.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace {
using namespace rope;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #condition); } while (false)

void near(double actual, double expected, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "actual " << actual << ", expected " << expected << ", tolerance " << tolerance << '\n';
        throw std::runtime_error("numerical mismatch");
    }
}

template <class Error, class Function>
void rejects(Function fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

constexpr std::array variants{Variant::Standard, Variant::LinearScale, Variant::NtkAware,
                              Variant::YaRN, Variant::LongRoPE};
constexpr std::array layouts{Layout::NeoX, Layout::GPTJ};
constexpr std::array backends{Backend::Scalar, Backend::Auto};
constexpr std::array<Position, 4> t{0, 1, 22, 63}, h{6, 3, 5, 29}, w{0, 61, 16, 2};

Frequencies make_freq(Variant variant, std::size_t dim) {
    std::vector<float> short_f(dim / 2, 1.0f), long_f(dim / 2);
    for (std::size_t i = 0; i < long_f.size(); ++i) {
        long_f[i] = 1.25f + static_cast<float>(i) * 0.125f;
    }
    Config config{dim, variant};
    config.scale = 8.0;
    config.short_factor = short_f;
    config.long_factor = long_f;
    return build_frequencies(config, 8192);
}

template <class T>
std::vector<T> samples(std::size_t count, unsigned seed = 234) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> distribution(-2, 2);
    std::vector<T> data(count);
    for (auto& value : data) {
        value = static_cast<T>(distribution(random));
    }
    return data;
}

template <class T>
bool identical(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void frequencies() {
    Config config{8};
    const auto standard = build_frequencies(config, 64);
    CHECK(standard.inv_freq.size() == 4 && standard.mscale == 1.0);
    config.variant = Variant::LinearScale;
    config.scale = 4.0;
    const auto linear = build_frequencies(config, 64);
    config.variant = Variant::NtkAware;
    const auto ntk = build_frequencies(config, 64);
    const double ntk_base = 10000.0 * std::pow(4.0, 8.0 / 6.0);
    config.variant = Variant::LongRoPE;
    config.original_context = 64;
    const std::array short_f{1.f, 2.f, 3.f, 4.f}, long_f{5.f, 7.f, 8.f, 11.f};
    config.short_factor = short_f;
    config.long_factor = long_f;
    const auto short_freq = build_frequencies(config, 64);
    const auto long_freq = build_frequencies(config, 65);
    const Table long_table(config, 65);
    const Table short_table(short_freq, 65);
    const Table distant(config, 131073);
    for (std::size_t i = 0; i < 4; ++i) {
        const double expected = std::pow(0.1, static_cast<double>(i));
        near(standard.inv_freq[i], expected);
        near(linear.inv_freq[i], expected / 4.0);
        near(ntk.inv_freq[i], std::pow(ntk_base, -static_cast<double>(i) / 4.0));
        near(short_freq.inv_freq[i], expected / short_f[i]);
        near(long_freq.inv_freq[i], expected / long_f[i]);
        near(long_table.row(64).cos[i], std::cos(64 * expected / long_f[i]), 4e-8);
        near(short_table.row(64).sin[i], std::sin(64 * expected / short_f[i]), 4e-8);
        near(distant.row(131072).sin[i], std::sin(131072 * expected / long_f[i]), 4e-8);
    }

    Config yarn{128, Variant::YaRN};
    const auto baseline = build_frequencies(Config{128}, 4096);
    const auto unit = build_frequencies(yarn, 4096);
    CHECK(unit.inv_freq == baseline.inv_freq && unit.mscale == 1.0);
    for (double scale : {2.0, 8.0, 32.0}) {
        yarn.scale = scale;
        const auto f = build_frequencies(yarn, 32768);
        near(f.mscale, 1.0 + 0.1 * std::log(scale));
        double previous = 1.0;
        // 4096 tokens, base 10000 and beta 32/1 bracket pairs 20 through 46.
        for (std::size_t i = 0; i < 64; ++i) {
            const double ratio = f.inv_freq[i] / baseline.inv_freq[i];
            const double ramp = std::clamp((static_cast<double>(i) - 20.0) / 26.0, 0.0, 1.0);
            near(ratio, std::lerp(1.0, 1.0 / scale, ramp));
            CHECK(ratio <= previous + 1e-15);
            previous = ratio;
        }
        const Table plain(f, 64), gain(f, 64, Amplitude::ApplyMscale);
        near(plain.mscale(), f.mscale);
        for (std::size_t i = 0; i < 64; ++i) {
            const double phase = 61.0 * f.inv_freq[i];
            near(plain.row(61).cos[i], std::cos(phase), 4e-8);
            near(gain.row(61).cos[i], std::cos(phase) * f.mscale, 8e-8);
            near(gain.row(61).sin[i], std::sin(phase) * f.mscale, 8e-8);
        }
    }
    yarn.beta_fast = 16;
    yarn.beta_slow = 4;
    const auto custom = build_frequencies(yarn, 32768);
    near(custom.inv_freq[24], baseline.inv_freq[24]);
    near(custom.inv_freq[36], baseline.inv_freq[36] / yarn.scale);
}

void formats() {
    for (unsigned bits = 0; bits <= 0xffffu; ++bits) {
        const auto word = static_cast<std::uint16_t>(bits);
        fp16 half;
        bf16 bfloat;
        half.bits = bfloat.bits = word;
        const auto a = static_cast<float>(half);
        const auto b = static_cast<float>(bfloat);
        if ((bits & 0x7fffu) > 0x7c00u) {
            CHECK(std::isnan(a));
        } else {
            CHECK(fp16(a).bits == word);
        }
        if ((bits & 0x7fffu) > 0x7f80u) {
            CHECK(std::isnan(b));
        } else {
            CHECK(bf16(b).bits == word);
        }
    }
    CHECK(fp16(1.0f + 0x1p-11f).bits == 0x3c00);
    CHECK(fp16(1.0f + 3 * 0x1p-11f).bits == 0x3c02);
    CHECK(fp16(65504.f).bits == 0x7bff && fp16(65520.f).bits == 0x7c00);
    CHECK(fp16(0x1p-25f).bits == 0 && fp16(3 * 0x1p-25f).bits == 2);
    CHECK(fp16(-0x1p-24f).bits == 0x8001);
    CHECK(bf16(1.0f + 0x1p-8f).bits == 0x3f80);
    CHECK(bf16(1.0f + 3 * 0x1p-8f).bits == 0x3f82);
    CHECK(bf16(-0.0f).bits == 0x8000);
}

template <class T>
double dot(const T* a, const T* b, std::size_t count) {
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        sum += static_cast<double>(static_cast<float>(a[i])) * static_cast<float>(b[i]);
    }
    return sum;
}

template <class T>
void norm_cases() {
    constexpr std::size_t heads = 3, dim = 128;
    constexpr double bound = std::is_same_v<T, float> ? 2e-7 : std::is_same_v<T, fp16> ? 6e-4 : 5e-3;
    const auto input = samples<T>(t.size() * heads * dim);
    for (auto variant : variants) {
        const auto freq = make_freq(variant, dim);
        for (auto amplitude : {Amplitude::Unit, Amplitude::ApplyMscale}) {
            const Table table(freq, 64, amplitude);
            const double gain = amplitude == Amplitude::Unit ? 1.0 : table.mscale();
            for (auto layout : layouts) {
                for (auto backend : backends) {
                    for (bool multimodal : {false, true}) {
                        auto data = input;
                        TensorView tensor{std::span{data}, heads, dim, layout};
                        if (multimodal) {
                            apply_mrope_3d(tensor, table, {t, h, w}, {16, 24, 24}, backend);
                        } else {
                            apply_rope_1d(tensor, table, t, backend);
                            if (gain == 1.0) {
                                CHECK(std::memcmp(data.data(), input.data(), heads * dim * sizeof(T)) == 0);
                            }
                        }
                        for (std::size_t j = 0; j < input.size(); j += dim) {
                            const auto* before = input.data() + j;
                            const auto* after = data.data() + j;
                            near(std::sqrt(dot(after, after, dim) / dot(before, before, dim)), gain,
                                 gain * bound);
                        }
                    }
                }
            }
        }
    }
}

void norms() {
    norm_cases<float>();
    norm_cases<fp16>();
    norm_cases<bf16>();
}

template <class T>
void relative_cases(double tolerance) {
    constexpr std::size_t dim = 131;
    const auto q = samples<T>(dim, 45);
    const auto k = samples<T>(dim, 62);
    for (auto variant : variants) {
        const Table table(make_freq(variant, 128), 64, Amplitude::ApplyMscale);
        for (auto layout : layouts) {
            for (auto backend : backends) {
                const auto score = [&](Position m, Position n, bool multimodal) {
                    auto a = q, b = k;
                    const auto rotate = [&](std::vector<T>& data, Position p) {
                        const TensorView view{std::span{data}, 1, dim, layout};
                        const std::array ids{p}, heights{p + 2}, widths{p / 2};
                        if (multimodal) {
                            apply_mrope_3d(view, table, {ids, heights, widths}, {17, 23, 24}, backend);
                        } else {
                            apply_rope_1d(view, table, ids, backend);
                        }
                    };
                    rotate(a, m);
                    rotate(b, n);
                    return dot(a.data(), b.data(), dim);
                };
                for (bool multimodal : {false, true}) {
                    near(score(6, 22, multimodal), score(40, 56, multimodal), tolerance);
                    near(score(54, 12, multimodal), score(42, 0, multimodal), tolerance);
                    const double gain = table.mscale();
                    const double expected = gain * gain * dot(q.data(), k.data(), 128) +
                                            dot(q.data() + 128, k.data() + 128, 3);
                    near(score(21, 21, multimodal), expected, tolerance);
                }
            }
        }
    }
}

void relative() {
    // Absolute error for an unnormalized dot of 131 values in [-2, 2].
    relative_cases<float>(8e-6);
    relative_cases<fp16>(0.05);
    relative_cases<bf16>(0.4);
}

template <class T>
void parity_cases() {
    constexpr std::size_t heads = 3;
    bool ran_avx2 = false;
    for (std::size_t pairs : {1u, 7u, 8u, 9u, 15u, 23u, 35u, 64u}) {
        const std::size_t dim = 2 * pairs + 3;
        const Sections split = pairs == 64 ? Sections{16, 24, 24} :
            Sections{pairs / 3, pairs / 4, pairs - pairs / 3 - pairs / 4};
        auto input = samples<T>(t.size() * heads * dim);
        if constexpr (std::is_same_v<T, fp16>) {
            for (std::size_t i = 0; i < input.size(); i += 7) {
                input[i] = fp16(static_cast<float>(input[i]) * 0x1p-17f);
            }
        }
        for (auto variant : variants) {
            if (pairs == 1 && variant == Variant::NtkAware) {
                continue;
            }
            const Table table(make_freq(variant, 2 * pairs), 64, Amplitude::ApplyMscale);
            for (auto layout : layouts) {
                auto run = [&](Backend backend, bool multimodal, bool equal) {
                    auto data = input;
                    TensorView tensor{std::span{data}, heads, dim, layout};
                    if (multimodal) {
                        const Positions3D ids = equal ? Positions3D{t, t, t} : Positions3D{t, h, w};
                        apply_mrope_3d(tensor, table, ids, split, backend);
                    } else {
                        apply_rope_1d(tensor, table, t, backend);
                    }
                    for (std::size_t j = 0; j < data.size(); j += dim) {
                        const auto start = j + 2 * pairs;
                        CHECK(std::memcmp(input.data() + start, data.data() + start, 3 * sizeof(T)) == 0);
                    }
                    return data;
                };
                const auto available = best_backend({std::span{input}, heads, dim, layout});
                ran_avx2 |= available == Backend::AVX2;
                for (bool multimodal : {false, true}) {
                    auto scalar = run(Backend::Scalar, multimodal, false);
                    CHECK(identical(scalar, run(available, multimodal, false)));
                    CHECK(identical(scalar, run(Backend::Auto, multimodal, false)));
                    if (!multimodal) {
                        CHECK(identical(scalar, run(available, true, true)));
                    }
                }
            }
        }
    }
    std::cout << (ran_avx2 ? "AVX2 + FMA" : "scalar fallback") << '\n';
}

void parity() {
    std::cout << "FP32 ";
    parity_cases<float>();
    std::cout << "FP16 ";
    parity_cases<fp16>();
    std::cout << "BF16 ";
    parity_cases<bf16>();
}

void sections() {
    constexpr std::size_t heads = 2, dim = 137, pairs = 64;
    const auto input = samples<float>(t.size() * heads * dim);
    const std::array<Position, t.size()> zeros{};
    for (auto variant : variants) {
        const auto freq = make_freq(variant, pairs * 2);
        const Table table(freq, 64);
        for (auto layout : layouts) {
            for (auto backend : backends) {
                for (auto split : {Sections{16, 24, 24}, Sections{9, 18, 37}, Sections{0, 64, 0}}) {
                    // Activate each axis alone as well as all axes together.
                    for (int axis = 0; axis < 4; ++axis) {
                        const Positions3D ids{axis == 0 || axis == 3 ? t : zeros,
                                              axis == 1 || axis == 3 ? h : zeros,
                                              axis == 2 || axis == 3 ? w : zeros};
                        auto data = input;
                        apply_mrope_3d({std::span{data}, heads, dim, layout}, table, ids, split, backend);
                        for (std::size_t start = 0; start < data.size(); start += dim) {
                            const auto token = start / dim / heads;
                            for (std::size_t i = 0; i < pairs; ++i) {
                                const auto position = i < split.temporal ? ids.temporal[token] :
                                    i < split.temporal + split.height ? ids.height[token] : ids.width[token];
                                const auto x = start + (layout == Layout::NeoX ? i : i * 2);
                                const auto y = x + (layout == Layout::NeoX ? pairs : 1);
                                if (position == 0) {
                                    CHECK(data[x] == input[x] && data[y] == input[y]);
                                    continue;
                                }
                                const double angle = position * freq.inv_freq[i];
                                const double c = std::cos(angle), s = std::sin(angle);
                                near(data[x], input[x] * c - input[y] * s, 4e-7);
                                near(data[y], input[x] * s + input[y] * c, 4e-7);
                            }
                            for (std::size_t i = 2 * pairs; i < dim; ++i) {
                                CHECK(data[start + i] == input[start + i]);
                            }
                        }
                    }
                }
            }
        }
    }
}

void validation() {
    using Invalid = std::invalid_argument;
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto invalid_config = [](const Config& config) {
        rejects<Invalid>([&] { (void)build_frequencies(config, 10); });
    };
    invalid_config({0});
    invalid_config({7});
    invalid_config({2, Variant::NtkAware});
    invalid_config({8, Variant::Standard, 1.0});
    invalid_config({8, Variant::Standard, inf});
    invalid_config({8, Variant::LinearScale, 10000, 0});
    invalid_config({8, Variant::NtkAware, 10000, inf});
    invalid_config({8, Variant::YaRN, 10000, 0.5});
    invalid_config({8, Variant::YaRN, 10000, 2, 0});
    invalid_config({8, Variant::YaRN, 10000, 2, 512, 1, 1});
    invalid_config({8, Variant::YaRN, 10000, 2, 512, 4, 0});
    invalid_config({8, static_cast<Variant>(99)});
    Config config{4, Variant::LongRoPE};
    invalid_config(config);
    const std::array factors{1.f, 1.5f};
    config.short_factor = factors;
    invalid_config(config);
    config.long_factor = std::span{factors}.first(1);
    invalid_config(config);
    const std::array bad_factors{1.f, -1.f};
    config.long_factor = bad_factors;
    invalid_config(config);
    rejects<Invalid>([] { Table bad(Config{8}, 0); });
    rejects<Invalid>([] { Table bad(Frequencies{}, 1); });
    rejects<Invalid>([] { Table bad(Frequencies{{-1.0}}, 1); });
    rejects<std::length_error>([&] { Table bad(Config{8}, max); });

    const Table table(Config{8}, 64);
    const auto before = samples<float>(t.size() * 8);
    auto data = before;
    const TensorView tensor{std::span{data}, 1, 8};
    const auto check_shape = [&](std::size_t heads, std::size_t dim, Layout layout = Layout::NeoX) {
        rejects<Invalid>([&] { apply_rope_1d({std::span{data}, heads, dim, layout}, table, t); });
    };
    check_shape(0, 8);
    check_shape(1, 0);
    check_shape(2, 4);
    check_shape(1, 9);
    check_shape(max, max);
    check_shape(1, 8, static_cast<Layout>(99));
    rejects<Invalid>([&] { apply_rope_1d(tensor, table, t, static_cast<Backend>(99)); });
    rejects<Invalid>([&] { apply_rope_1d(tensor, table, std::span{t}.first(2)); });
    rejects<Invalid>([&] { apply_mrope_3d(tensor, table, {t, h, w}, {2, 1, 2}); });
    rejects<Invalid>([&] { apply_mrope_3d(tensor, table, {t, h, w}, {1, 1, 1}); });
    rejects<Invalid>([&] { apply_mrope_3d(tensor, table, {t, h, w}, {max, 3, 2}); });
    rejects<Invalid>([&] { apply_mrope_3d(tensor, table, {t, {}, w}, {1, 1, 2}); });
    rejects<std::out_of_range>([&] { (void)table.row(64); });
    for (Position invalid : {-1, 64}) {
        auto bad = w;
        bad.back() = invalid;
        rejects<std::out_of_range>([&] { apply_rope_1d(tensor, table, bad); });
        rejects<std::out_of_range>([&] { apply_mrope_3d(tensor, table, {t, h, bad}, {1, 1, 2}); });
    }
    if (best_backend(tensor) == Backend::Scalar) {
        rejects<std::runtime_error>([&] { apply_rope_1d(tensor, table, t, Backend::AVX2); });
    }
    apply_rope_1d({std::span<float>{}, 1, 8}, table, {});
    CHECK(identical(before, data));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view group(argv[1]);
    try {
        if (group == "frequencies") frequencies();
        else if (group == "formats") formats();
        else if (group == "norms") norms();
        else if (group == "relative") relative();
        else if (group == "parity") parity();
        else if (group == "sections") sections();
        else if (group == "validation") validation();
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << group << " failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
