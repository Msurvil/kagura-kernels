// SPDX-License-Identifier: MIT
#include "telemetry/diff.hpp"
#include "telemetry/sink.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace telemetry;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(\
    std::string("line ") + std::to_string(__LINE__) + " failed: " #condition); } while (false)

template<class Error, class F>
void expect_throw(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

struct TestDir {
    fs::path path;
    explicit TestDir(std::string_view name) : path("telemetry-test-" + std::string(name)) {
        CHECK(fs::create_directory(path));
    }
    ~TestDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void spsc_stress() {
    constexpr std::uint32_t total = 2'000'000;
    constexpr std::uint32_t capacity = 4096;
    SpscRing ring(capacity);
    std::atomic<std::uint32_t> consumed{0};
    std::atomic<bool> abort{false};
    std::uint32_t corrupt = 0;
    std::thread consumer([&] {
        Event event{};
        for (std::uint32_t i = 0; i < total; ++i) {
            while (!ring.try_pop(event)) {
                if (abort.load(std::memory_order_relaxed)) {
                    return;
                }
                std::this_thread::yield();
            }
            if (event.sequence != i || event.stage != i % 17 || event.latency_ns != i * 8191ULL + 1) {
                ++corrupt;
            }
            if ((i + 1) % 256 == 0 || i + 1 == total) {
                consumed.store(i + 1, std::memory_order_release);
            }
        }
    });

    // Pace outside try_push. The watermark guarantees room without retrying
    // failed pushes or hiding drops, across hundreds of physical wraps.
    for (std::uint32_t i = 0; i < total; ++i) {
        while (i - consumed.load(std::memory_order_acquire) >= capacity) {
            std::this_thread::yield();
        }
        if (!ring.try_push({i * 8191ULL + 1, i % 17, i})) {
            abort.store(true, std::memory_order_relaxed);
            break;
        }
    }
    consumer.join();
    std::cout << "consumed=" << consumed.load() << " dropped=" << ring.dropped()
              << " corrupted=" << corrupt << '\n';
    CHECK(consumed == total && ring.dropped() == 0 && corrupt == 0);
}

void overflow() {
    static_assert(alignof(SpscRing) >= 64);
    expect_throw<std::invalid_argument>([] { SpscRing invalid(0); });
    expect_throw<std::invalid_argument>([] { SpscRing invalid(7); });
    for (const unsigned capacity : {1u, 8u}) {
        SpscRing ring(capacity);
        Event event{};
        CHECK(!ring.try_pop(event));
        for (unsigned i = 0; i < capacity; ++i) {
            CHECK(ring.try_push({i, stage::engram, i}));
        }
        for (unsigned i = 0; i < 100'000; ++i) {
            CHECK(!ring.try_push({42, 0, 0}));
        }
        CHECK(ring.dropped() == 100'000);
        for (unsigned i = 0; i < capacity; ++i) {
            CHECK(ring.try_pop(event) && event.sequence == i && event.latency_ns == i);
            CHECK(ring.try_push({3, 1, i + capacity}));
        }
        for (unsigned i = 0; i < capacity; ++i) {
            CHECK(ring.try_pop(event) && event.sequence == i + capacity);
        }
        CHECK(!ring.try_pop(event) && ring.dropped() == 100'000);
    }
}

void histogram_accuracy() {
    std::mt19937_64 rng(121);
    std::uniform_int_distribution<std::uint64_t> uniform(1, Histogram::max_ns);
    std::lognormal_distribution<double> lognormal(11.0, 2.1);
    std::uniform_int_distribution<std::uint64_t> jitter(1, 9999);
    auto evaluate = [](std::string_view name, auto generate) {
        Histogram histogram;
        std::vector<std::uint64_t> exact(100'003);
        for (auto& value : exact) {
            value = generate();
            histogram.record(value);
        }
        std::sort(exact.begin(), exact.end());
        const auto measured = histogram.quantiles();
        std::cout << name << " relative error";
        for (std::size_t i = 0; i < measured.size(); ++i) {
            const auto p = percentiles[i];
            const auto expected = exact[(exact.size() * p + 999) / 1000 - 1];
            const auto reference = static_cast<double>(expected);
            const double error = std::abs(static_cast<double>(measured[i]) / reference - 1.0);
            std::cout << ' ' << quantile_keys[i] << '=' << error * 100 << '%';
            CHECK(error < 0.01);
            CHECK(measured[i] == histogram.quantile_per_mille(p));
        }
        std::cout << '\n';
    };
    evaluate("uniform", [&] { return uniform(rng); });
    evaluate("lognormal", [&] {
        return static_cast<std::uint64_t>(std::clamp(lognormal(rng), 1.0, 60e9));
    });
    evaluate("bimodal", [&] {
        return (rng() % 10 < 8 ? 10'000ULL : 2'000'000'000ULL) + jitter(rng);
    });
}

void histogram_bounds() {
    Histogram h;
    CHECK(h.quantiles() == Quantiles{} && h.quantile_per_mille(999) == 0);
    expect_throw<std::out_of_range>([&] { (void)h.quantile_per_mille(0); });
    expect_throw<std::out_of_range>([&] { (void)h.quantile_per_mille(1001); });
    double worst = 0;
    for (std::size_t i = 1; i < Histogram::bucket_count; ++i) {
        const auto low = Histogram::lower_ns(i);
        const auto high = i + 1 < Histogram::bucket_count
                        ? Histogram::lower_ns(i + 1) - 1 : Histogram::max_ns;
        Histogram endpoints;
        endpoints.record(low);
        endpoints.record(high);
        CHECK(endpoints.counts()[i] == 2);
        const auto estimate = endpoints.quantile_per_mille(500);
        CHECK(estimate >= low && estimate <= high);
        for (const auto ns : {low, high}) {
            const double ratio = static_cast<double>(estimate) / static_cast<double>(ns);
            worst = std::max(worst, std::abs(ratio - 1.0));
        }
    }
    std::cout << "buckets=" << Histogram::bucket_count - 1 << " worst=" << worst * 100 << "%\n";
    CHECK(worst < 0.004);
    h.record(0);
    h.record(UINT64_MAX);
    CHECK(h.counts()[1] == 1 && h.counts().back() == 1);
    Histogram full;
    full.record(42, UINT64_MAX);
    CHECK(full.quantile_per_mille(1000) == 42 && full.quantiles().back() == 42);
    expect_throw<std::overflow_error>([&] { full.record(1); });
    expect_throw<std::overflow_error>([&] { full.merge(h); });
    CHECK(full.count() == UINT64_MAX && full.counts()[1] == 0);
}

void merge_commutativity() {
    Snapshot a, b, all;
    for (std::uint64_t i = 1; i <= 50'000; ++i) {
        const auto id = static_cast<StageId>(i % 6);
        const auto ns = i * i;
        (i % 5 ? a : b).record(id, ns);
        all.record(id, ns);
    }
    a.record(97, 5);
    all.record(97, 5);
    a.dropped = 2;
    b.dropped = 7;
    all.dropped = 9;
    auto ab = a;
    ab.merge(b);
    auto ba = b;
    ba.merge(a);
    CHECK(ab == ba && ab == all);
}

void json_round_trip() {
    TestDir dir("round-trip");
    const auto file = dir.path / "snapshot.json";
    Snapshot snapshot;
    CHECK(snapshot_from_json(to_json(snapshot)) == snapshot);
    snapshot.dropped = UINT64_MAX;
    for (StageId id = 0; id < 5; ++id) {
        for (std::size_t i = 1; i < Histogram::bucket_count; i += 5) {
            snapshot.record(id, Histogram::lower_ns(i));
        }
    }
    snapshot.stages[UINT32_MAX].record(Histogram::max_ns, UINT64_MAX);
    snapshot.stages.try_emplace(123);
    save_snapshot(file, snapshot);
    const auto reloaded = load_snapshot(file);
    CHECK(snapshot == reloaded && to_json(snapshot) == to_json(reloaded));
    const auto reordered = snapshot_from_json(
        " \n { \"stages\" : [] , \"dropped\": 42,\t\"schema\" : \"telemetry/v1\" }");
    CHECK(reordered.dropped == 42 && reordered.stages.empty());
}

void json_validation() {
    Snapshot snapshot;
    snapshot.record(stage::d2h, 256);
    const auto valid = to_json(snapshot);
    auto reject = [](const std::string& data) {
        expect_throw<std::invalid_argument>([&] { (void)snapshot_from_json(data); });
    };
    for (std::size_t i = 0; i + 1 < valid.size(); ++i) {
        reject(valid.substr(0, i));
    }
    reject(valid + "{}");
    auto mutate = [&](std::string_view from, std::string_view to) {
        auto data = valid;
        data.replace(valid.find(from), from.size(), to);
        reject(data);
    };
    mutate("telemetry/v1", "telemetry/v2");
    mutate("dropped", "schema");
    mutate("\"id\":0", "\"id\":-1");
    mutate("\"id\":0", "\"id\":4294967296");
    mutate("\"count\":1", "\"count\":2");
    mutate("\"count\":1", "\"count\":01");
    mutate("\"count\":1", "\"count\":18446744073709551616");
    mutate("d2h", "h2d");
    mutate("\"p50\":256", "\"p50\":42");
    mutate("[256,1]", "[257,1]");
    mutate("[256,1]", "[0,1]");
    mutate("[256,1]", "[256,0]");
    mutate("[256,1]", "[256,1],[256,1]");
    const auto start = valid.find("{\"id\"");
    const auto stage_data = valid.substr(start, valid.find('\n', start) - start);
    mutate(stage_data, stage_data + "," + stage_data);
}

void regression_threshold() {
    Snapshot before, after;
    before.stages[stage::cpu_moe].record(100, 1000);
    after.stages[stage::cpu_moe].record(100, 998);
    after.stages[stage::cpu_moe].record(110, 2); // Only P99.9 moves.
    before.record(stage::engram, 130);
    after.record(stage::engram, 100);
    before.record(stage::h2d, 1);
    after.record(99, 20);
    const auto pass = compare(before, after, 10.0);
    const auto fail = compare(before, after, 9.99);
    CHECK(!pass.regressed() && fail.regressed());
    CHECK(fail.stages.size() == 4);
    const auto& row = fail.stages[0];
    CHECK(row.id == stage::cpu_moe && row.regressed());
    CHECK(!row.changes[3].regressed && row.changes[4].regressed);
    CHECK(row.changes[4].delta_pct == 10.0);
    CHECK(fail.stages[1].status() == "pass" && *fail.stages[1].changes[0].delta_pct < 0);
    CHECK(fail.stages[2].status() == "removed" && !fail.stages[2].changes[0].delta_pct);
    CHECK(fail.stages[3].status() == "added" && !fail.stages[3].changes[0].delta_pct);
    CHECK(to_json(fail).find("\"delta_pct\":null") != std::string::npos);
    CHECK(to_markdown(fail).find("**REGRESSION**") != std::string::npos);
    CHECK(to_markdown(pass).find("**PASS**") != std::string::npos);
    expect_throw<std::invalid_argument>([&] { (void)compare(before, after, -1); });
    expect_throw<std::invalid_argument>([&] {
        (void)compare(before, after, std::numeric_limits<double>::quiet_NaN());
    });
}

void async_snapshots() {
    TestDir dir("live");
    const auto output = dir.path / "live.json";
    AsyncSink sink({output, 8192, 5ms});
    for (unsigned round = 1; round <= 3; ++round) {
        for (unsigned i = 0; i < 5000; ++i) {
            CHECK(sink.record(71, i + 1));
        }
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (true) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            if (fs::exists(output)) {
                const auto live = load_snapshot(output);
                if (live.stages.contains(71) && live.stages.at(71).count() == round * 5000) {
                    break;
                }
            }
            std::this_thread::sleep_for(1ms);
        }
    }
    const auto& final = sink.stop();
    CHECK(final == load_snapshot(output) && final.dropped == 0);
    CHECK(&sink.stop() == &final);
    CHECK(!sink.record(71, 100));
}

void sink_shutdown() {
    TestDir dir("shutdown");
    const auto file = dir.path / "final.json";
    {
        AsyncSink sink({file, 8192, 1h});
        for (unsigned i = 0; i < 8192; ++i) {
            CHECK(sink.record(stage::nvme, 1'000'000 + i));
        }
    }
    const auto saved = load_snapshot(file);
    CHECK(saved.dropped == 0 && saved.stages.at(stage::nvme).count() == 8192);
    AsyncSink tiny({file, 1, 1h});
    unsigned accepted = 0;
    for (unsigned i = 0; i < 100'000; ++i) {
        accepted += tiny.record(stage::d2h, 42);
    }
    const auto& final = tiny.stop();
    CHECK(final.dropped == tiny.dropped() && accepted + final.dropped == 100'000);
    CHECK(final.stages.at(stage::d2h).count() == accepted);
    CHECK(final == load_snapshot(file));
}

void sink_errors() {
    TestDir dir("sink-errors");
    const auto file = dir.path / "snapshot.json";
    expect_throw<std::invalid_argument>([&] { AsyncSink invalid({file, 8, 0ms}); });
    expect_throw<std::invalid_argument>([&] { AsyncSink invalid({file, 8, 1s, file}); });
    expect_throw<std::runtime_error>([&] { AsyncSink invalid({file, 8, 1s, dir.path / "missing"}); });
    AsyncSink sink({dir.path / "missing" / "snapshot.json", 8, 1h});
    CHECK(sink.record(1, 42));
    expect_throw<fs::filesystem_error>([&] { sink.stop(); });
    expect_throw<fs::filesystem_error>([&] { sink.stop(); });
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
#define RUN(test) if (name == #test) { test(); return 0; }
        RUN(spsc_stress)
        RUN(overflow)
        RUN(histogram_accuracy)
        RUN(histogram_bounds)
        RUN(merge_commutativity)
        RUN(json_round_trip)
        RUN(json_validation)
        RUN(regression_threshold)
        RUN(async_snapshots)
        RUN(sink_shutdown)
        RUN(sink_errors)
        throw std::invalid_argument("unknown test");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
