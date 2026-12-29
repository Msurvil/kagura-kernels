#include "reference.hpp"
#include "blocks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace vnni_iq;
using enum Format;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " + #expr); } while (false)

constexpr Backend backends[] = {Backend::scalar, Backend::avx2, Backend::avx_vnni};

const char* name(Backend b) {
    switch (b) {
    case Backend::scalar: return "scalar";
    case Backend::avx2: return "AVX2";
    case Backend::avx_vnni: return "AVX-VNNI";
    default: return "automatic";
    }
}

void put(std::byte* p, unsigned value, unsigned length = 2) {
    for (unsigned i = 0; i < length; ++i)
        p[i] = static_cast<std::byte>((value >> (8 * i)) & 255);
}

void set_sums(Q8K& q) {
    for (unsigned i = 0; i < 16; ++i) {
        int sum = 0;
        for (unsigned j = 0; j < 16; ++j) sum += q.qs[16 * i + j];
        q.bsums[i] = static_cast<std::int16_t>(sum);
    }
}

std::vector<Q8K> activations(std::size_t count) {
    std::mt19937 rng(152);
    std::vector<Q8K> x(count);
    for (auto& a : x) {
        a.d = (static_cast<int>(rng() % 2001) - 1000) * 0.000021f;
        for (auto& q : a.qs) q = static_cast<std::int8_t>(static_cast<int>(rng() % 256) - 128);
        set_sums(a);
    }
    return x;
}

void codebooks() {
    // FNV-1a over the original ggml byte sequences identified in NOTICE.
    constexpr auto start = 0xcbf29ce484222325ull;
    const auto update = [](std::uint64_t h, unsigned b) {
        return (h ^ b) * 0x100000001b3ull;
    };
    const auto digest = [&](const auto& grid) {
        std::uint64_t h = start;
        for (auto entry : grid)
            for (unsigned i = 0; i < 8; ++i)
                h = update(h, static_cast<unsigned>((entry >> (i * 8)) & 255));
        return h;
    };
    CHECK(digest(detail::iq2_grid) == 0xbb4ee025b5ac6e8eull);
    CHECK(digest(detail::iq1_grid) == 0x6703ed863501ae2eull);
    std::uint64_t h = start;
    for (auto entry : detail::iq2_signs) {
        unsigned mask = 0;
        for (unsigned i = 0; i < 8; ++i) {
            const int s = detail::lane(entry, i);
            CHECK(s == -1 || s == 1);
            if (s < 0) mask |= 1u << i;
        }
        h = update(h, mask);
    }
    CHECK(h == 0xf19ba8f8c3292ba5ull);
    CHECK(block_bytes(iq2_xxs) == 66 && block_bytes(iq1_s) == 50 && sizeof(Q8K) == 292);
}

void binary16() {
    static_assert(detail::half(0x3c00) == 1.0f && detail::half(1) == 0x1p-24f);
    for (unsigned i = 0; i <= 65535; ++i) {
        const float a = detail::half(static_cast<std::uint16_t>(i));
        const double b = reference::binary16(i);
        if (std::isnan(b)) CHECK(std::isnan(a));
        else CHECK(a == b && std::signbit(a) == std::signbit(b));
    }
}

void known_blocks() {
    std::array<Q8K, 1> x{};
    x[0].d = 1;
    std::fill_n(x[0].qs, 256, std::int8_t{1});
    set_sums(x[0]);
    std::array<std::byte, 132> w2{};
    std::array<std::byte, 100> w1{};
    put(w2.data(), 0x3c00);
    put(w2.data() + 66, 0x3c00);
    w2[68] = std::byte{1}; // first lane has magnitude 43
    put(w2.data() + 72, 0xf0000001, 4); // negate lanes 0 and 7, scale 31/8
    put(w1.data(), 0x3c00);
    put(w1.data() + 50, 0x3c00);
    std::fill(w1.begin() + 52, w1.end(), std::byte{255});
    std::array<float, 2> a{}, b{};
    const std::array batch{Expert{iq1_s, w1, a}, Expert{iq2_xxs, w2, b}};
    for (auto backend : backends) {
        if (!supported(backend)) continue;
        Dispatcher d(3, 1, backend);
        CHECK(d.run(batch, x) == Status::ok);
        CHECK(a[0] == -224 && a[1] == 3360);
        CHECK(b[0] == 256 && b[1] == 956.375f);
    }
}

void check_rows(const Expert& e, std::span<const Q8K> x) {
    const auto stride = e.row_stride_bytes ? e.row_stride_bytes : block_bytes(e.format) * x.size();
    for (std::size_t r = 0; r < e.output.size(); ++r) {
        const auto ref = reference::dot(e.format, e.weights.data() + stride * r, x);
        CHECK(std::abs(ref.value - e.output[r]) <= 2e-6 * ref.magnitude + 1e-12);
    }
}

void exhaustive(Format f) {
    // 32,768 vectors: every IQ2 code/sign pair or IQ1 code/scale/delta triple.
    constexpr unsigned rows = 1024;
    const auto bytes = block_bytes(f);
    std::vector<std::byte> storage(rows * bytes + 1);
    auto w = std::span(storage).subspan(1);
    for (unsigned r = 0; r < rows; ++r) {
        auto* p = w.data() + r * bytes;
        put(p, 0x3c00);
        for (unsigned g = 0; g < 8; ++g) {
            unsigned m = (f == iq1_s) ? (r / 64) << 12 : ((r + g) % 16) << 28;
            for (unsigned k = 0; k < 4; ++k) {
                const unsigned i = r * 32 + g * 4 + k;
                if (f == iq2_xxs) {
                    const unsigned pair = (i * 1237) & 32767;
                    put(p + 2 + g * 8 + k, pair & 255, 1);
                    m |= (pair >> 8) << (7 * k);
                } else {
                    const unsigned code = (i * 887) & 2047;
                    put(p + 2 + g * 4 + k, code & 255, 1);
                    m |= (code >> 8) << (3 * k);
                }
            }
            if (f == iq2_xxs) put(p + 6 + 8 * g, m, 4);
            else put(p + 34 + 2 * g, m);
        }
    }
    const auto x = activations(1);
    std::vector<float> out(rows);
    const std::array batch{Expert{f, w, out}};
    for (auto b : backends) {
        if (!supported(b)) continue;
        Dispatcher d(3, 7, b);
        CHECK(d.run(batch, x) == Status::ok);
        check_rows(batch[0], x);
    }
}

void extremes() {
    std::array<Q8K, 1> x{};
    std::array<std::byte, 66> w2{};
    std::array<std::byte, 50> w1{};
    std::fill(w1.begin() + 2, w1.end(), std::byte{255});
    for (unsigned g = 0; g < 8; ++g) {
        put(w2.data() + 2 + 8 * g, 0xffffffffu, 4);
        put(w2.data() + 6 + 8 * g, 0xffffffffu, 4);
    }
    std::array<float, 1> a{}, b{};
    const std::array batch{Expert{iq2_xxs, w2, a}, Expert{iq1_s, w1, b}};
    for (auto backend : backends) {
        if (!supported(backend)) continue;
        Dispatcher d(2, 1, backend);
        for (int q : {-128, -127, 0, 127}) {
            std::fill_n(x[0].qs, 256, static_cast<std::int8_t>(q));
            set_sums(x[0]);
            for (auto scale : {0u, 1u, 0xbc00u, 0x7bffu}) {
                put(w2.data(), scale);
                put(w1.data(), scale);
                for (float delta : {0.0f, 1.0f, -0.125f}) {
                    x[0].d = delta;
                    CHECK(d.run(batch, x) == Status::ok);
                    for (const auto& e : batch) check_rows(e, x);
                }
            }
        }
    }
}

struct Matrix {
    Format format;
    std::size_t stride;
    std::vector<std::byte> storage;
    std::vector<float> out;

    Matrix(Format f, std::size_t rows, std::size_t blocks, std::size_t pad, std::mt19937& rng)
        : format(f), stride(block_bytes(f) * blocks + pad),
          storage(1 + (rows ? rows * stride - pad : 0)), out(rows + 2, -12345.0f) {
        for (auto& v : storage) v = static_cast<std::byte>(rng() & 255);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto half = (rng() & 0x8000) | (0x1c00 + rng() % 0x2000);
                put(storage.data() + 1 + r * stride + b * block_bytes(f),
                    static_cast<unsigned>(half));
            }
    }

    Expert view() {
        return {format, std::span(storage).subspan(1), std::span(out).subspan(1, out.size() - 2),
                stride};
    }
};

struct Cosine {
    double aa = 0, ab = 0, bb = 0;
    void add(double a, double b) {
        aa += a * a;
        ab += a * b;
        bb += b * b;
    }
    double value() const { return ab / std::sqrt(aa * bb); }
};

void mixed_cosine() {
    const auto x = activations(17);
    std::mt19937 rng(930);
    std::vector<Matrix> matrices;
    std::vector<Expert> batch;
    std::vector<reference::Result> truth;
    for (unsigned i = 0; i < 10; ++i)
        matrices.emplace_back(i % 2 ? iq2_xxs : iq1_s, 91 + 3 * i, x.size(), i, rng);
    for (unsigned i : {7, 8, 4, 3, 0, 9, 6, 5, 1, 2}) {
        const auto e = matrices[i].view();
        batch.push_back(e);
        for (std::size_t r = 0; r < e.output.size(); ++r)
            truth.push_back(reference::dot(e.format, e.weights.data() + r * e.row_stride_bytes, x));
    }
    for (auto b : backends) {
        if (!supported(b)) continue;
        Dispatcher d(4, 13, b);
        for (const auto& e : batch)
            std::fill(e.output.begin(), e.output.end(), std::numeric_limits<float>::quiet_NaN());
        CHECK(d.run(batch, x) == Status::ok);
        Cosine iq1, iq2, mixed;
        std::size_t i = 0;
        for (const auto& e : batch) {
            for (float y : e.output) {
                const auto ref = truth[i++];
                CHECK(std::abs(y - ref.value) <= 2e-6 * ref.magnitude + 1e-12);
                (e.format == iq1_s ? iq1 : iq2).add(y, ref.value);
                mixed.add(y, ref.value);
            }
        }
        std::cout.precision(16);
        std::cout << name(b) << " IQ1_S " << iq1.value() << " IQ2_XXS " << iq2.value()
                  << " mixed " << mixed.value() << '\n';
        CHECK(iq1.value() >= 0.9995 && iq2.value() >= 0.9995 && mixed.value() >= 0.9995);
    }
}

void ragged_tiles() {
    const auto x = activations(3);
    std::mt19937 rng(720);
    std::vector<Matrix> matrices;
    std::vector<Expert> batch;
    for (unsigned rows : {0, 1, 0, 33, 15, 16, 17, 0, 71, 9, 0})
        matrices.emplace_back(matrices.size() % 2 ? iq1_s : iq2_xxs, rows, x.size(), rows % 7, rng);
    for (auto& m : matrices) batch.push_back(m.view());
    std::vector<float> duplicate(batch[3].output.size());
    batch.push_back({batch[3].format, batch[3].weights, duplicate, batch[3].row_stride_bytes});
    const auto original = matrices;
    Dispatcher scalar(1, 16, Backend::scalar);
    CHECK(scalar.run(batch, x) == Status::ok);
    const auto gold = matrices;
    const std::size_t tiles[] = {1, 2, 16, 70, 128, std::numeric_limits<std::size_t>::max()};
    for (auto tile : tiles) {
        Dispatcher d(5, tile);
        for (unsigned n = 0; n < 7; ++n) {
            for (auto& e : batch) std::fill(e.output.begin(), e.output.end(), 999.0f);
            std::reverse(batch.begin(), batch.end());
            CHECK(d.run(batch, x) == Status::ok);
            for (std::size_t i = 0; i < matrices.size(); ++i) {
                CHECK(matrices[i].storage == original[i].storage);
                CHECK(matrices[i].out == gold[i].out);
            }
            CHECK(std::equal(duplicate.begin(), duplicate.end(), gold[3].out.begin() + 1));
        }
    }
}

void validation() {
    const auto x = activations(1);
    std::array<std::byte, 100> w{};
    std::array<float, 2> a{17, 18}, b{19, 20};
    std::array batch{Expert{iq1_s, w, a}, Expert{iq1_s, w, b}};
    Dispatcher d(3, 1);
    auto reject = [&](Expert invalid, Status expected) {
        batch[1] = invalid;
        CHECK(d.run(batch, x) == expected);
        CHECK(a[0] == 17 && a[1] == 18 && b[0] == 19 && b[1] == 20);
    };
    reject({static_cast<Format>(42), w, b}, Status::invalid_format);
    reject({iq2_xxs, w, b}, Status::short_weights);
    reject({iq1_s, std::span(w).first(99), b}, Status::short_weights);
    reject({iq1_s, {}, b}, Status::short_weights);
    reject({iq1_s, w, b, 49}, Status::invalid_stride);
    reject({iq1_s, w, b, 51}, Status::short_weights);
    reject({iq1_s, w, b, std::numeric_limits<std::size_t>::max()}, Status::size_overflow);
    batch[1] = {iq1_s, w, b};
    CHECK(d.run(batch, x) == Status::ok);
    CHECK(a[0] == 0 && a[1] == 0 && b[0] == 0 && b[1] == 0);
}

void empty() {
    Dispatcher d(4, 2);
    CHECK(d.run({}, {}) == Status::ok);
    const auto x = activations(1);
    CHECK(d.run({}, x) == Status::ok);
    const std::array no_rows{Expert{iq2_xxs, {}, {}}, Expert{iq1_s, {}, {}}};
    CHECK(d.run(no_rows, x) == Status::ok);
    std::array<float, 9> a;
    a.fill(3);
    const std::array batch{Expert{iq2_xxs, {}, std::span(a).first(5)},
                           Expert{iq1_s, {}, std::span(a).subspan(5), 9}};
    CHECK(d.run(batch, {}) == Status::ok);
    for (auto y : a) CHECK(y == 0);
}

void dispatch() {
    CHECK(supported(Backend::automatic) && supported(Backend::scalar));
    auto invalid = [](std::size_t threads, std::size_t tile, Backend b) {
        try { Dispatcher d(threads, tile, b); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    CHECK(invalid(0, 1, Backend::automatic));
    CHECK(invalid(1, 0, Backend::automatic));
    CHECK(invalid(1, 1, static_cast<Backend>(99)));
    auto best = Backend::scalar;
    for (auto b : backends) {
        if (supported(b)) {
            best = b;
            Dispatcher d(1, 16, b);
            CHECK(d.backend() == b && d.threads() == 1);
        } else {
            CHECK(invalid(1, 1, b));
        }
    }
    Dispatcher d(4);
    std::cout << "selected " << name(d.backend()) << '\n';
    CHECK(d.backend() == best && d.threads() == 4);
}

void concurrency() {
    Dispatcher d(4, 3);
    std::atomic<bool> ok{true};
    auto client = [&](unsigned seed) {
        std::mt19937 rng(seed);
        const auto x = activations(seed);
        Matrix one(iq1_s, 43, x.size(), 3, rng);
        Matrix two(iq2_xxs, 57, x.size(), 7, rng);
        std::array batch{one.view(), two.view()};
        Dispatcher scalar(1, 3, Backend::scalar);
        if (scalar.run(batch, x) != Status::ok) ok = false;
        const auto a = one.out;
        const auto b = two.out;
        for (unsigned i = 0; i < 100; ++i) {
            std::swap(batch[0], batch[1]);
            for (auto& e : batch) std::fill(e.output.begin(), e.output.end(), 1.0f);
            if (d.run(batch, x) != Status::ok || a != one.out || b != two.out) ok = false;
        }
    };
    {
        std::jthread first(client, 1);
        std::jthread second(client, 3);
        client(2);
    }
    CHECK(ok.load());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        const std::string_view test(argv[1]);
        if (test == "codebooks") codebooks();
        else if (test == "binary16") binary16();
        else if (test == "known_blocks") known_blocks();
        else if (test == "exhaustive_iq2") exhaustive(vnni_iq::Format::iq2_xxs);
        else if (test == "exhaustive_iq1") exhaustive(vnni_iq::Format::iq1_s);
        else if (test == "extremes") extremes();
        else if (test == "mixed_cosine") mixed_cosine();
        else if (test == "ragged_tiles") ragged_tiles();
        else if (test == "validation") validation();
        else if (test == "empty") empty();
        else if (test == "dispatch") dispatch();
        else if (test == "concurrency") concurrency();
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
