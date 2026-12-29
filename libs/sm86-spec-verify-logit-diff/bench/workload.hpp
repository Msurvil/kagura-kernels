// SPDX-License-Identifier: MIT
#pragma once

#include <spec_verify/verify.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace bench {

using namespace spec_verify;
constexpr int vocab = 32768;
constexpr int groups = 9;

struct Workload {
    std::vector<float> target, draft;
    std::vector<std::int32_t> proposals;
    std::vector<Result> results;
    Batch batch;
    bool reject_last;

    Workload(int size, int m, Mode mode, Format format, bool reject)
        : target(size * (m + 1) * vocab), draft(size * m * vocab), proposals(size * m),
          results(size), batch{target.data(), mode == Mode::sample ? draft.data() : nullptr,
              proposals.data(), results.data(), nullptr, size, m, vocab, mode, format, 42, 800},
          reject_last(reject) {
        // Identical dense rows force acceptance. Masking the final proposed
        // token only in P forces a nontrivial residual on the rejection path.
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j <= m; ++j) {
                auto* p = target.data() + (i * (m + 1) + j) * vocab;
                const int best = (i * 57 + j * 1493 + 13) % vocab;
                for (int k = 0; k < vocab; ++k) p[k] = float((k + i + j) % 256 + 1) / 128;
                p[best] = 3;
                if (j == m) continue;
                const int step = i * m + j;
                proposals[step] = best;
                std::copy_n(p, vocab, draft.data() + step * vocab);
                if (reject_last && j + 1 == m)
                    p[best] = format == Format::logits ? -std::numeric_limits<float>::infinity() : 0;
            }
        }
    }

    void report(std::array<double, groups> us) const {
        const auto mask = reject_last ? 1ull << (batch.steps - 1) : 0ull;
        for (const auto r : results) {
            if (r.accepted_count != batch.steps - int(reject_last) || r.rollback_mask != mask ||
                r.bonus_token < 0 || r.bonus_token >= vocab) {
                std::fprintf(stderr, "Unexpected verification result\n");
                std::exit(EXIT_FAILURE);
            }
        }
        std::sort(us.begin(), us.end());
        const double latency = us[groups / 2];
        const bool greedy = batch.mode == Mode::greedy;
        const auto bytes = (target.size() + (greedy ? 0 : draft.size())) * sizeof(float);
        std::printf("%-6s %-7s %-6s %2d %2d %6d %12.3f %10.3f\n", greedy ? "greedy" : "sample",
                    batch.format == Format::logits ? "logits" : "weights",
                    reject_last ? "reject" : "accept",
                    batch.batch_size, batch.steps, vocab, latency, double(bytes) / latency / 1e3);
    }
};

template<class Run>
void run_all(Run run) {
    std::puts("mode   format  path    B  M  vocab     us/batch       GB/s");
    for (int size : {1, 8}) {
        for (int m : {1, 5, 8}) {
            for (auto mode : {Mode::greedy, Mode::sample}) {
                for (auto format : {Format::logits, Format::probabilities}) {
                    if (mode == Mode::greedy && format == Format::probabilities) continue;
                    for (bool reject : {false, true}) {
                        if (reject && (m != 5 || mode == Mode::greedy)) continue;
                        Workload w(size, m, mode, format, reject);
                        run(w);
                    }
                }
            }
        }
    }
}

} // namespace bench
