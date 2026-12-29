#include "longctx/attention.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace longctx;
using Clock = std::chrono::steady_clock;
constexpr std::size_t width = 64, budget = 16, chunk = 1024, queries = 32;
constexpr std::size_t max_context = 128 * 1024, repeats = 5;
using Query = std::array<float, width>;
double checksum = 0;

template<class F>
double timed_us(F operation) {
    const auto start = Clock::now();
    operation();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

double median(std::array<double, repeats> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[repeats / 2];
}

struct Inputs {
    std::vector<float> keys, values;
    std::array<Query, queries> prompts{};

    Inputs() : keys(max_context * width), values(keys.size()) {
        std::mt19937 generator(12345);
        auto noise = [&] { return float(generator() >> 8) * 0x1p-23f - 1.0f; };
        for (auto& q : prompts) {
            for (auto& x : q) x = 1.75f * noise();
        }
        // Local correlations make centroid search useful. Variable spread
        // makes the attention-mass oracle sensitive to more than the mean.
        for (std::size_t b = 0; b < block_count(max_context); ++b) {
            Query center;
            for (auto& x : center) x = noise();
            const float spread = 0.8f + 0.6f * noise();
            for (std::size_t t = 0; t < block_tokens; ++t) {
                const auto first = (b * block_tokens + t) * width;
                for (std::size_t d = 0; d < width; ++d) {
                    keys[first + d] = center[d] + spread * noise();
                    values[first + d] = noise();
                }
            }
        }
    }
};

class Experiment {
    const Inputs& inputs_;
    std::size_t context_;
    SparseBlockIndex index_;
    QueryWorkspace work_;
    AttentionWorkspace attention_;
    Query output_{};

    void ingest(ElasticKvArena& arena, std::size_t first, std::size_t count, bool sparse) {
        const std::span<const float> keys(inputs_.keys.data() + first * width, count * width);
        const std::span<const float> values(inputs_.values.data() + first * width, count * width);
        arena.resize(0, first + count);
        arena.write(0, first, keys, values);
        if (sparse) index_.append(keys);
    }

    void attend(const ElasticKvArena& arena, const Query& q, bool sparse) {
        auto view = arena.read(0);
        if (sparse) {
            const auto ids = index_.select(q, budget, work_);
            attention_.sparse(view, q, ids, output_);
        } else {
            attention_.dense(view, q, output_);
        }
        checksum += output_.front();
    }

    struct Prefill {
        double sampled_ms;
        double projected_s;
    };

    Prefill prefill(bool sparse) {
        ElasticKvArena arena(width);
        arena.create(0);
        index_.clear();
        double attention_us = 0;
        const auto elapsed = timed_us([&] {
            for (std::size_t first = 0; first < context_; first += chunk) {
                ingest(arena, first, chunk / 2, sparse);
                const auto& q = inputs_.prompts[(first / chunk) % queries];
                attention_us += timed_us([&] { attend(arena, q, sparse); });
                ingest(arena, first + chunk / 2, chunk / 2, sparse);
            }
        });
        return {elapsed / 1e3, (elapsed + (chunk - 1) * attention_us) / 1e6};
    }

    double recall(const ElasticKvArena& arena) {
        QueryWorkspace oracle(index_.blocks());
        std::size_t hits = 0;
        auto view = arena.read(0);
        for (const auto& q : inputs_.prompts) {
            const auto mass = attention_.dense(view, q, output_);
            const auto relevant = oracle.rank(mass, budget);
            for (auto id : index_.select(q, budget, work_)) {
                hits += std::find(relevant.begin(), relevant.end(), id) != relevant.end();
            }
        }
        return double(hits) / (queries * budget);
    }

    double decode(ElasticKvArena& arena, bool sparse) {
        std::array<double, repeats> samples{};
        for (std::size_t r = 0; r <= repeats; ++r) {
            const auto start = context_ - queries;
            index_.clear();
            ingest(arena, 0, start, sparse);
            const auto us = timed_us([&] {
                for (std::size_t i = 0; i < queries; ++i) {
                    ingest(arena, start + i, 1, sparse);
                    attend(arena, inputs_.prompts[i], sparse);
                }
            }) / queries;
            if (r) samples[r - 1] = us;
        }
        return median(samples);
    }

    double selection_latency() {
        std::array<double, repeats> samples{};
        for (std::size_t r = 0; r <= repeats; ++r) {
            const auto us = timed_us([&] {
                for (const auto& q : inputs_.prompts) {
                    checksum += index_.select(q, budget, work_).front();
                }
            }) / queries;
            if (r) samples[r - 1] = us;
        }
        return median(samples);
    }

public:
    Experiment(const Inputs& inputs, std::size_t context)
        : inputs_(inputs), context_(context), index_(width, context),
          work_(block_count(context)), attention_(context) {}

    void report() {
        std::array<double, repeats> dense_ms{}, sparse_ms{}, dense_s{}, sparse_s{};
        prefill(false);
        prefill(true);
        for (std::size_t r = 0; r < repeats; ++r) {
            const auto dense = prefill(false);
            const auto sparse = prefill(true);
            dense_ms[r] = dense.sampled_ms;
            sparse_ms[r] = sparse.sampled_ms;
            dense_s[r] = dense.projected_s;
            sparse_s[r] = sparse.projected_s;
        }
        ElasticKvArena arena(width);
        arena.create(0);
        const double dense_us = decode(arena, false);
        const double sparse_us = decode(arena, true);
        const double index_us = selection_latency();
        const auto quality = recall(arena);
        std::cout << context_ / 1024 << "K " << std::setprecision(3)
                  << index_us << ' ' << quality << ' ' << dense_us << ' ' << sparse_us << ' '
                  << dense_us / sparse_us << ' ' << median(dense_ms) << ' ' << median(sparse_ms)
                  << ' ' << median(dense_s) << ' ' << median(sparse_s) << ' '
                  << median(dense_s) / median(sparse_s) << std::endl;
    }
};

void elastic() {
    std::array<double, repeats> grow{}, evict{}, drain{};
    constexpr std::size_t payload = max_context * width * 2 * sizeof(float);
    for (std::size_t r = 0; r <= repeats; ++r) {
        ElasticKvArena arena(width);
        arena.create(0);
        arena.create(1);
        const auto grow_us = timed_us([&] {
            for (auto n : {1024, 32768, 131072}) {
                arena.resize(0, n);
                arena.resize(1, n);
            }
        });
        arena.set_idle(0);
        const auto evict_us = timed_us([&] { arena.evict_idle(); });
        const auto after = arena.stats();
        const auto drain_us = timed_us([&] { arena.drain(); });
        const auto final = arena.stats();
        if (after.peak_bytes != 2 * payload || after.reclaimed_bytes != payload ||
            after.reserved_bytes != payload || final.reserved_bytes ||
            final.allocated_bytes != final.reclaimed_bytes) {
            throw std::runtime_error("unexpected KV accounting");
        }
        if (r) {
            grow[r - 1] = grow_us;
            evict[r - 1] = evict_us;
            drain[r - 1] = drain_us;
        }
    }
    std::cout << "elastic peak_B=" << 2 * payload << " evicted_B=" << payload
              << " final_B=0 grow_us=" << median(grow)
              << " grow_GiB/s=" << (2 * payload / 1073741824.0) * 1e6 / median(grow)
              << " evict_compact_us=" << median(evict)
              << " reclaim_GiB/s=" << (payload / 1073741824.0) * 1e6 / median(evict)
              << " drain_us=" << median(drain) << '\n';
}

} // namespace

int main() {
    const Inputs inputs;
    std::cout << std::fixed << "backend=" << (avx2_available() ? "avx2+fma" : "scalar")
              << " dim=" << width << " B=" << budget << " chunk=" << chunk
              << " queries=" << queries << " repeats=" << repeats << '\n'
              << "ctx index_us recall@B dense_us sparse_us decode_x sampled_dense_ms "
                 "sampled_sparse_ms projected_dense_s projected_sparse_s prefill_x\n";
    for (auto k : {4, 16, 32, 64, 128}) Experiment(inputs, k * 1024).report();
    elastic();
    std::cout << "checksum=" << checksum << '\n';
    return std::isfinite(checksum) ? 0 : 1;
}
