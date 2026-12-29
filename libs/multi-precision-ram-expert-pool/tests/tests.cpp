// SPDX-License-Identifier: MIT
#include "fixture.hpp"
#include "grids.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

std::size_t allocations() noexcept;

namespace {
using namespace mpram;
using namespace mpram::detail;
using namespace fixture;
using namespace std::chrono_literals;
constexpr std::array backends{Backend::scalar, Backend::avx2, Backend::avx_vnni};
constexpr std::size_t H = 512, I = 256;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

void layouts() {
    CHECK(sizeof(MXFP4) == 17 && sizeof(IQ2_XXS) == 66 && sizeof(IQ1_S) == 50);
    CHECK(row_bytes(Format::MXFP4, 5120) == 2720);
    CHECK(row_bytes(Format::IQ2_XXS, 5120) == 1320);
    CHECK(row_bytes(Format::IQ1_S, 2304) == 450);
    CHECK(row_bytes(Format::MXFP4, 48) == 0);
    CHECK(row_bytes(Format::IQ1_S, 32) == 0);
    CHECK(half(0x3c00) == 1 && half(0xc000) == -2);
    CHECK(half(1) == 0x1p-24f && half(0x8001) == -0x1p-24f);
    CHECK(std::isinf(half(0x7c00)) && std::isnan(half(0x7c01)));
    for (int e = 0; e < 256; ++e) CHECK(mx_scale[e] == std::ldexp(1.f, e - 128));
    const auto actual = resolve(Backend::automatic).backend;
    CHECK(actual == (available(Backend::avx_vnni) ? Backend::avx_vnni :
                     available(Backend::avx2) ? Backend::avx2 : Backend::scalar));
}

std::uint64_t fingerprint(std::span<const std::uint64_t> grid) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto word : grid)
        for (int i = 0; i < 8; ++i, word >>= 8)
            hash = (hash ^ (word & 255)) * 1099511628211ULL;
    return hash;
}

void codebooks() {
    CHECK(fingerprint(iq2xxs_grid) == 0xbb4ee025b5ac6e8eULL);
    CHECK(fingerprint(iq1s_grid) == 0x6703ed863501ae2eULL);
    CHECK(reinterpret_cast<std::uintptr_t>(&signs) % 32 == 0);
    for (int i = 0; i < 128; ++i) {
        int product = 1;
        for (int j = 0; j < 8; ++j) {
            const int s = signs.lanes[i][j];
            if (j < 7) CHECK(s == ((i & (1 << j)) ? -1 : 1));
            product *= s;
        }
        CHECK(product == 1);
    }
}

// Probe individual lanes. Expected values below are independent of the kernels.
void known_vectors() {
    std::array<Byte, 17> mx{127};
    for (int i = 0; i < 16; ++i) mx[1+i] = Byte(i | ((15-i) << 4));
    constexpr float fp4[] = {0,.5f,1,1.5f,2,3,4,6,0,-.5f,-1,-1.5f,-2,-3,-4,-6};
    // Four signs 0, 1, 3, 127 (including parity). Subscale 15.5/4.
    std::array<Byte, 66> iq2{0,0x3c, 0,64,78,255};
    constexpr unsigned aux = (15u << 28) | (127u << 21) | (3u << 14) | (1u << 7);
    for (int j = 0; j < 4; ++j) iq2[6+j] = Byte(aux >> (8*j));
    constexpr int signed_grid[] = {
        8,8,8,8,8,8,8,8, -8,25,8,25,8,43,8,-8,
        -8,-25,8,43,8,8,25,8, -8,-25,-8,-8,-25,-43,-43,-43};
    // Indices 257, 838, 1362 and 2047. Scale 11.
    std::array<Byte, 50> iq1{0,0x3c, 1,70,82,255};
    iq1[34] = 0x59;
    iq1[35] = 0x5f;
    constexpr int lanes[] = {1,0,1,0,1,-1,0,-1, 1,-1,0,1,0,1,-1,0,
                              -1,1,0,1,1,0,1,0, 1,1,1,1,1,1,1,1};

    for (auto b : backends) if (available(b)) {
        const auto& k = resolve(b);
        for (int j = 0; j < 32; ++j) {
            Q8 input[8]{};
            input[0].values[j] = 1;
            input[0].scale = 1;
            CHECK(k.dot[0](mx.data(), input, 32) == fp4[j < 16 ? j : 31-j]);
            CHECK(k.dot[1](iq2.data(), input, 256) == signed_grid[j] * 3.875f);
            iq1[35] = 0x5f;
            CHECK(k.dot[2](iq1.data(), input, 256) == (lanes[j] + .125f) * 11);
            iq1[35] = 0xdf;
            CHECK(k.dot[2](iq1.data(), input, 256) == (lanes[j] - .125f) * 11);
        }
    }
}

void quantization() {
    Random rng;
    auto input = activations(32, rng);
    for (float scale : {0.f, 1.f, 1e-38f, 1e35f}) {
        std::array<float, 32> x;
        for (int j = 0; j < 32; ++j) x[j] = input[j] * scale;
        x[5] = scale;
        x[29] = -scale;
        Q8 ref;
        scalar.quantize(x.data(), &ref);
        CHECK(ref.scale == scale / 127.f);
        CHECK(ref.values[5] == (scale ? 127 : 0));
        CHECK(ref.values[29] == (scale ? -127 : 0));
        for (auto b : backends) if (available(b)) {
            Q8 q;
            resolve(b).quantize(x.data(), &q);
            CHECK(q.scale == ref.scale);
            CHECK(std::equal(q.values, q.values + 32, ref.values));
        }
    }
}

double cosine(std::span<const float> x, std::span<const float> y) {
    const auto dot = [](auto a, auto b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.0); };
    return dot(x,y) / std::sqrt(dot(x,x) * dot(y,y));
}

void parity(Format f) {
    Random rng;
    constexpr std::size_t n = 5120, rows = 103;
    const auto stride = row_bytes(f, n);
    std::vector<Byte> weights(stride * rows + 1);
    fill(std::span(weights).subspan(1), f, rng);
    auto x = activations(n, rng);
    std::vector<Q8> q(n / 32);
    std::vector<float> actual(rows), ref(rows);
    for (auto b : backends) if (available(b)) {
        const auto& k = resolve(b);
        for (std::size_t i = 0; i < q.size(); ++i) k.quantize(x.data() + i*32, &q[i]);
        for (std::size_t i = 0; i < rows; ++i)
            actual[i] = k.dot[unsigned(f)](weights.data() + 1 + i*stride, q.data(), n);
        if (b == Backend::scalar) ref = actual;
        std::cout << "backend " << int(b) << " cosine " << cosine(ref, actual) << '\n';
        CHECK(cosine(ref, actual) >= .999999);
        for (std::size_t i = 0; i < rows; ++i)
            CHECK(std::abs(ref[i] - actual[i]) <= .0001f * (1 + std::abs(ref[i])));
    }
}

struct Layer {
    Random rng;
    Expert a{formats[0], H, I, rng}, b{formats[1], H, I, rng}, c{formats[2], H, I, rng};
    std::array<ExpertSlotView, 3> slots{a.view(), b.view(1), c.view()};
    std::vector<float> input = activations(2*H, rng);
    Config config{H, I, 3, 2, 4};

    std::vector<float> run(Backend backend) {
        config.backend = backend;
        Pool pool(config);
        std::vector<float> out(3*H);
        CHECK(pool.run_layer_mixed(slots, input, out));
        return out;
    }
};

void mixed_layer() {
    Layer layer;
    const auto ref = layer.run(Backend::scalar);
    for (auto b : backends) if (available(b)) {
        const auto out = layer.run(b);
        for (std::size_t i = 0; i < 3; ++i) {
            const double score = cosine(std::span(ref).subspan(i*H, H), std::span(out).subspan(i*H, H));
            std::cout << "backend " << int(b) << " slot " << i << " cosine " << score << '\n';
            CHECK(score >= .999);
        }
    }
}

void scattered_views() {
    Layer layer;
    Pool pool(layer.config);
    std::vector<float> ref(3*H), actual(3*H);
    CHECK(pool.run_layer_mixed(layer.slots, layer.input, ref));
    std::array<std::vector<Byte>, 3> separate;
    for (unsigned s = 0; s < 3; ++s) {
        auto& slot = layer.slots[s];
        const auto size = I * row_bytes(slot.format, H);
        const auto* src = static_cast<const Byte*>(slot.w13) + size;
        separate[s].resize(size + 1);
        std::copy_n(src, size, separate[s].data() + 1);
        slot.up = separate[s].data() + 1; // Deliberately unaligned
    }
    CHECK(pool.run_layer_mixed(layer.slots, layer.input, actual));
    CHECK(actual == ref);
    // A write between calls must be visible on the very next submission.
    std::fill(separate[1].begin(), separate[1].end(), 0);
    CHECK(pool.run_layer_mixed(layer.slots, layer.input, actual));
    CHECK(std::all_of(actual.begin()+H, actual.begin()+2*H, [](float x){ return x == 0; }));
    CHECK(std::equal(actual.begin(), actual.begin()+H, ref.begin()));
    CHECK(std::equal(actual.begin()+2*H, actual.end(), ref.begin()+2*H));
}

void row_tiles() {
    Layer l;
    Pool pool({H,I,8,8,8});
    for (std::size_t m : {1,4,5,8}) {
        std::vector<ExpertSlotView> slots(m);
        for (std::size_t j = 0; j < m; ++j) {
            slots[j] = l.slots[j % 3];
            slots[j].token = j;
        }
        auto x = activations(m*H, l.rng);
        std::vector<float> out(m*H), reference(H);
        CHECK(pool.run_layer_mixed(slots, x, out));
        WorkerTiles total;
        for (std::size_t j = 0; j < pool.workers(); ++j) {
            const auto t = pool.worker_tiles(j);
            CHECK(t.gate_up && t.down);
            total.gate_up += t.gate_up;
            total.down += t.down;
        }
        CHECK(total.gate_up == m*I/32 && total.down == m*H/32);
        for (std::size_t j = 0; j < m; ++j) {
            slots[j].token = 0;
            CHECK(pool.run_layer_mixed(std::span(slots).subspan(j,1), std::span(x).subspan(j*H,H), reference));
            CHECK(std::equal(reference.begin(), reference.end(), out.begin() + j*H));
        }
    }
}

void topology() {
    const auto cores = discover_cores();
    CHECK(!cores.empty());
#ifdef __linux__
    cpu_set_t mask;
    CHECK(sched_getaffinity(0,sizeof(mask),&mask) == 0);
    for (auto core : cores) CHECK(CPU_ISSET(core.cpu,&mask));
#endif
    constexpr Core hybrid[] = {{0,1,true}, {1,2,false}, {1,3,true}, {0,4,false}};
    auto plan = select_cores(hybrid, 1);
    CHECK(plan.size() == 3 && plan[0].cpu == 2 && plan[0].group == 1);
    CHECK(plan[1].cpu == 4 && plan[2].cpu == 1);
    CHECK(select_cores(hybrid, 2).size() == 2);
    CHECK(select_cores(hybrid, 7).size() == 2);
    CHECK(select_cores(hybrid, 0, 1)[0].cpu == 2);
    Pool pool({H,I,1,1,4,1});
    CHECK(pool.workers() == select_cores(cores, 1, 4).size());
#if defined(__linux__) || defined(_WIN32)
    CHECK(pool.pinned_workers() == pool.workers());
#endif
}

void await_park(Pool& pool) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (pool.parked_workers() != pool.workers() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(50us);
    CHECK(pool.parked_workers() == pool.workers());
}

void rounds() {
    Layer l;
    Pool pool(l.config);
    std::vector<float> ref(3*H), out(3*H);
    CHECK(pool.run_layer_mixed(l.slots,l.input,ref));
    for (int j = 0; j < 20; ++j) {
        pool.begin_round();
        CHECK(pool.run_layer_mixed(l.slots,l.input,out));
        CHECK(ref == out);
        if (j % 2) pool.park_idle();
        else pool.end_round();
        await_park(pool);
    }
    pool.begin_round();
    await_park(pool); // Active rounds must also have bounded warm time.
    pool.end_round();
}

void concurrent() {
    Layer l;
    Pool pool(l.config);
    std::vector<float> ref(3*H), a(3*H), b(3*H);
    CHECK(pool.run_layer_mixed(l.slots, l.input, ref));
    std::atomic<bool> ok{true};
    auto submit = [&](std::vector<float>& out) {
        for (int j = 0; j < 32; ++j) {
            if (j % 4 == 0) pool.begin_round();
            if (!pool.run_layer_mixed(l.slots,l.input,out) || out != ref) ok = false;
        }
    };
    std::thread first(submit, std::ref(a)), second(submit, std::ref(b));
    for (int j = 0; j < 1024; ++j) {
        pool.park_idle();
        pool.end_round();
        std::this_thread::yield();
    }
    first.join();
    second.join();
    CHECK(ok);
    pool.park_idle();
    await_park(pool);
}

void zero_allocations() {
    Layer l;
    Pool pool(l.config);
    std::vector<float> out(3*H);
    const auto before = allocations();
    for (int i = 0; i < 16; ++i) {
        CHECK(pool.run_layer_mixed(l.slots, l.input, out));
        if (i == 0) pool.begin_round();
    }
    pool.end_round();
    CHECK(allocations() == before);
}

void invalid_shapes() {
    Layer l;
    Pool pool(l.config);
    std::vector<float> out(3*H, 17.f);
    auto slots = l.slots;
    CHECK(!pool.run_layer_mixed({}, l.input, out));
    CHECK(!pool.run_layer_mixed(slots, std::span(l.input).subspan(1), out));
    CHECK(!pool.run_layer_mixed(slots, l.input, std::span(out).subspan(1)));
    slots[2].token = 2;
    CHECK(!pool.run_layer_mixed(slots, l.input, out));
    slots[2] = {static_cast<Format>(42), slots[0].w13, slots[1].w2};
    CHECK(!pool.run_layer_mixed(slots, l.input, out));
    slots[2] = {formats[2], nullptr, nullptr};
    CHECK(!pool.run_layer_mixed(slots, l.input, out));
    CHECK(std::all_of(out.begin(),out.end(),[](float f) { return f == 17; }));
    for (auto n : {std::size_t{0},std::size_t{33},std::size_t(-32)}) {
        bool threw = false;
        try { Pool invalid({n,I,1}); }
        catch (const std::logic_error&) { threw = true; }
        CHECK(threw);
    }
    for (auto b : backends) if (!available(b)) {
        bool threw = false;
        try { (void)resolve(b); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

void exact_swiglu() {
    // Each row selects element zero with Gate=1, Up=-2, Down=3.
    std::array<MXFP4,64> w13{};
    std::array<MXFP4,32> down{};
    for (int j=0; j<32; ++j) {
        w13[j] = {127,{2}};
        w13[32+j] = {127,{12}};
        down[j] = {127,{5}};
    }
    std::array<float,32> in{}, out{};
    const ExpertSlotView slots[] = {{formats[0],w13.data(),down.data()}};
    Pool pool({32,32,1,1,1});
    for (float v : {1.f,-1.f,0.f}) {
        in[0] = v;
        CHECK(pool.run_layer_mixed(slots,in,out));
        const auto expected = -6*v*v/(1+std::exp(-v));
        for (float f : out) CHECK(std::abs(f - expected) < 1e-5f);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    if (name == "layouts") layouts();
    else if (name == "codebooks") codebooks();
    else if (name == "known_vectors") known_vectors();
    else if (name == "quantization") quantization();
    else if (name == "mxfp4") parity(formats[0]);
    else if (name == "iq2_xxs") parity(formats[1]);
    else if (name == "iq1_s") parity(formats[2]);
    else if (name == "mixed_layer") mixed_layer();
    else if (name == "avx_vnni") {
        if (!available(Backend::avx_vnni)) return 77;
        known_vectors();
        for (auto f : formats) parity(f);
        mixed_layer();
    }
    else if (name == "scattered_views") scattered_views();
    else if (name == "row_tiles") row_tiles();
    else if (name == "topology") topology();
    else if (name == "rounds") rounds();
    else if (name == "concurrent") concurrent();
    else if (name == "zero_allocations") zero_allocations();
    else if (name == "invalid_shapes") invalid_shapes();
    else if (name == "exact_swiglu") exact_swiglu();
    else return 2;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Failure in " << argv[1] << " at " << e.what() << '\n';
    return 1;
}
