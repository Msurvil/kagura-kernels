// SPDX-License-Identifier: MIT
#include "../support/fixture.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <thread>

namespace {
namespace rf = router_fused;
using enum rf::ScoringMode;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); std::abort(); \
} } while (false)

// Independent oracle: scalar FP64 dot, explicit full softmax or sigmoid, full
// sort and renormalization. This shares no selection or scoring code with the library.
void compare_row(const float* x, const rf::Router& router, int e, int k, const rf::Route* got) {
    struct Entry {
        int id;
        double weight;
        double rank;
    };
    std::array<Entry, rf::max_experts> entries{};
    double max_z = -std::numeric_limits<double>::infinity();
    for (int id = 0; id < e; ++id) {
        double z = 0;
        for (int i = 0; i < rf::hidden; ++i) {
            z += static_cast<double>(x[i]) * router.matrix[id * rf::hidden + i];
        }
        entries[id] = {id, z, 0};
        max_z = std::max(max_z, z);
    }
    double denominator = 0;
    for (int id = 0; id < e; ++id) {
        double& w = entries[id].weight;
        w = router.mode == Softmax ? std::exp(w - max_z) : 1.0 / (1.0 + std::exp(-w));
        denominator += w;
    }
    for (int id = 0; id < e; ++id) {
        auto& entry = entries[id];
        if (router.mode == Softmax) {
            entry.weight /= denominator;
        }
        entry.rank = entry.weight + (router.correction_bias ? router.correction_bias[id] : 0.0);
    }
    std::sort(entries.begin(), entries.begin() + e, [](Entry a, Entry b) {
        return a.rank == b.rank ? a.id < b.id : a.rank > b.rank;
    });
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        sum += entries[i].weight;
    }
    for (int i = 0; i < k; ++i) {
        const double expected = entries[i].weight / sum * router.routed_scaling_factor;
        CHECK(got[i].expert_id == static_cast<unsigned>(entries[i].id));
        CHECK(std::abs(got[i].weight - expected) < 1e-5);
    }
}

void verify(const rf::Request& r) {
    rf::Mailbox mailbox{};
    for (auto& route : mailbox.routes) {
        route = {UINT32_MAX, -1};
    }
    CHECK(rf::route_cpu(r, mailbox));
    CHECK(mailbox.acquire() == 1);
    int pos = 0;
    for (int token = 0; token < r.tokens; ++token) {
        const float* x = r.inputs + token * rf::hidden;
        compare_row(x, r.current, r.experts, rf::current_k, mailbox.routes + pos);
        pos += rf::current_k;
        compare_row(x, r.peek, r.experts, r.k_peek, mailbox.routes + pos);
        pos += r.k_peek;
    }
    for (; pos < rf::max_tokens * (rf::current_k + rf::max_peek_k); ++pos) {
        CHECK(mailbox.routes[pos].expert_id == UINT32_MAX && mailbox.routes[pos].weight == -1);
    }
}

void scores(rf::ScoringMode mode) {
    fixture::Data data;
    data.randomize();
    auto r = data.request(3, 384, 7, mode);
    verify(r);
    data.vary_input_scale();
    verify(r);
    if (mode == SigmoidBias) {
        data.bias[383] = 2;  // force selection, but this bias must not enter the weight
        data.bias[0] = -2;
        r.peek.correction_bias = nullptr;
        verify(r);
    }
}

void ties() {
    fixture::Data data;
    for (auto mode : {Softmax, SigmoidBias}) {
        verify(data.request(2, 384, 8, mode));  // every expert equal
    }
    data.tied();
    for (auto mode : {Softmax, SigmoidBias}) {
        for (int k = 6; k <= 8; ++k) {
            verify(data.request(2, 384, k, mode));
            verify(data.request(1, 64, k, mode));  // ties straddle the cutoff
        }
    }
    data.bias_tied();
    verify(data.request(3, 384, 8, SigmoidBias));
}

void independent_peek() {
    fixture::Data data;
    data.x[rf::hidden - 1] = 1;
    data.x[rf::hidden] = -1;
    for (int id = 0; id < 64; ++id) {
        const int base = id * rf::hidden;
        const float value = static_cast<float>(id) / 16;
        data.current[base] = data.current[base + rf::hidden - 1] = value;
        data.peek[base] = data.peek[base + rf::hidden - 1] = -value;
    }
    auto r = data.request(2, 64, 8, SigmoidBias);
    r.current = data.request(2, 64, 8, Softmax).current;
    verify(r);
    rf::Mailbox mailbox{};
    CHECK(rf::route_cpu(r, mailbox));
    CHECK(mailbox.routes[0].expert_id == 63 && mailbox.routes[6].expert_id == 0);
    CHECK(mailbox.routes[14].expert_id == 0 && mailbox.routes[20].expert_id == 63);
}

void shapes() {
    fixture::Data data;
    data.randomize();
    for (int e : {64, 256, 384}) {
        for (int m = 1; m <= 8; ++m) {
            for (int k = 6; k <= 8; ++k) {
                verify(data.request(m, e, k, (m + k) % 2 == 0 ? Softmax : SigmoidBias));
            }
        }
    }
}

void extremes() {
    fixture::Data data;
    data.x[0] = 1;
    for (int id = 0; id < 64; ++id) {
        data.current[id * rf::hidden] = 10000.0f - static_cast<float>(id);
        data.peek[id * rf::hidden] = -10000.0f;
    }
    auto r = data.request(1, 64, 8, SigmoidBias);
    r.current = data.request(1, 64, 8, Softmax).current;
    rf::Mailbox mailbox{};
    CHECK(rf::route_cpu(r, mailbox));
    float total = 0;
    for (int i = 0; i < 6; ++i) {
        CHECK(mailbox.routes[i].expert_id == static_cast<unsigned>(i));
        total += mailbox.routes[i].weight;
    }
    CHECK(std::abs(total - 1.75f) < 1e-6f);
    for (int i = 6; i < 14; ++i) {
        CHECK(mailbox.routes[i].weight == 0.625f / 8);
    }
    r.current.routed_scaling_factor = 0;
    CHECK(rf::route_cpu(r, mailbox));
    CHECK(mailbox.routes[0].weight == 0);
}

void doorbell() {
    fixture::Data data;
    data.x[0] = 1;
    rf::Mailbox mailbox{};
    std::atomic<unsigned> consumed{0};
    constexpr unsigned count = 128;
    std::thread producer([&] {
        auto r = data.request(1, 64, 7, Softmax);
        for (unsigned step = 1; step <= count; ++step) {
            while (consumed.load(std::memory_order_acquire) != step - 1) {
                std::this_thread::yield();
            }
            data.current[(step % 64) * rf::hidden] = 2;
            data.peek[(63 - step % 64) * rf::hidden] = 3;
            CHECK(rf::route_cpu(r, mailbox));
            data.current[(step % 64) * rf::hidden] = 0;
            data.peek[(63 - step % 64) * rf::hidden] = 0;
        }
    });
    for (unsigned step = 1; step <= count; ++step) {
        while (mailbox.acquire() != step) {
            std::this_thread::yield();
        }
        CHECK(mailbox.routes[0].expert_id == step % 64);
        CHECK(mailbox.routes[6].expert_id == 63 - step % 64);
        CHECK(mailbox.routes[12].weight > 0);
        consumed.store(step, std::memory_order_release);
    }
    producer.join();
    mailbox.sequence = UINT32_MAX;
    CHECK(rf::route_cpu(data.request(1, 64, 6, Softmax), mailbox));
    CHECK(mailbox.acquire() == 1);
}

void validation() {
    fixture::Data data;
    const auto good = data.request(1, 64, 6, Softmax);
    rf::Mailbox box{};
    box.sequence = 91;
    box.routes[0] = {42, 0.75f};
    const auto reject = [&](auto mutate) {
        auto bad = good;
        mutate(bad);
        CHECK(!rf::valid(bad) && !rf::route_cpu(bad, box));
        CHECK(box.acquire() == 91 && box.routes[0].expert_id == 42 && box.routes[0].weight == 0.75f);
    };
    reject([](auto& r) { r.inputs = nullptr; });
    reject([](auto& r) { r.current.matrix = nullptr; });
    reject([](auto& r) { r.peek.matrix = nullptr; });
    reject([](auto& r) { r.tokens = 0; });
    reject([](auto& r) { r.tokens = 9; });
    reject([](auto& r) { r.experts = 128; });
    reject([](auto& r) { r.k_peek = 5; });
    reject([](auto& r) { r.k_peek = 9; });
    reject([](auto& r) { r.current.mode = static_cast<rf::ScoringMode>(12); });
    reject([](auto& r) { r.peek.correction_bias = r.inputs; });
    reject([](auto& r) { r.current.routed_scaling_factor = -1; });
    reject([](auto& r) { r.peek.routed_scaling_factor = std::numeric_limits<float>::infinity(); });
}
}  // namespace

int main(int argc, char** argv) {
    const std::string_view test = argc == 2 ? argv[1] : "";
    if (test == "softmax") scores(Softmax);
    else if (test == "sigmoid_bias") scores(SigmoidBias);
    else if (test == "ties") ties();
    else if (test == "independent_peek") independent_peek();
    else if (test == "shapes") shapes();
    else if (test == "extremes") extremes();
    else if (test == "doorbell") doorbell();
    else if (test == "validation") validation();
    else return 2;
    return 0;
}
