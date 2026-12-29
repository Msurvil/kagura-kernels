#pragma once

#include "trace_dedup/splitter.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <numeric>
#include <utility>
#include <string>
#include <unordered_map>
#include <vector>

namespace synthetic {

struct Record {
    std::string id, text, project, prompt;
    double score;
};

inline std::vector<Record> generate(std::size_t families, bool include_exact) {
    std::vector<Record> data;
    data.reserve(families * (include_exact ? 5 : 4));
    for (std::size_t family = 0; family < families; ++family) {
        const auto id = std::to_string(family);
        const auto variable = "v" + id + "_";
        for (int edits : {0, -1, 1, 3, 8}) {
            if (edits == -1 && !include_exact) continue;
            std::string text = "def solve_" + id + "(items):\n    " + variable + "0 = 0\n";
            if (edits == -1) text += "    # alternate formatting\n\n";
            for (int step = 0; step < 12; ++step) {
                const auto slot = std::to_string(family * 12 + step);
                const auto changed = (step + static_cast<int>(family % 12)) % 12 < edits;
                text += "    " + variable + std::to_string(step + 1);
                text += edits == -1 ? "=" : " = ";
                text += changed ? "adjust_" : "combine_";
                text += slot + "(" + variable + std::to_string(step) + ", items[" + slot + "])\n";
            }
            text += "    return " + variable + "12\n";
            // The exact copy can introduce a project link absent on its winner.
            data.push_back({id + "_" + std::to_string(edits), std::move(text),
                            edits == -1 || edits == 8 ? "repo" + std::to_string(family / 2) : "",
                            edits == 1 || edits == 8 ? "task" + id : "",
                            static_cast<double>(edits)});
        }
    }
    return data;
}

inline std::vector<trace_dedup::Trace> views(const std::vector<Record>& records) {
    std::vector<trace_dedup::Trace> traces;
    traces.reserve(records.size());
    for (const auto& r : records) traces.push_back({r.id, r.text, r.score, r.project, r.prompt});
    return traces;
}

inline std::size_t leaks(std::span<const trace_dedup::Trace> traces,
                         const trace_dedup::SplitResult& result) {
    using namespace trace_dedup;
    std::size_t violations = 0;
    std::unordered_map<std::string_view, Partition> projects, prompts;
    for (std::size_t i = 0; i < traces.size(); ++i) {
        const auto side = result.partition[i];
        auto check = [&](auto& map, std::string_view key) {
            if (key.empty()) return;
            if (map.try_emplace(key, side).first->second != side) ++violations;
        };
        check(projects, traces[i].project);
        check(prompts, traces[i].prompt);
        if (side != result.partition[result.detection.cluster_of[i]]) ++violations;
    }
    return violations;
}

// Independent reference for the generated, quote-free token corpus. Keep
// literal windows so the ground truth does not depend on the rolling hash.
inline std::vector<std::string> reference_keys(std::string_view input) {
    const auto text = trace_dedup::normalize(input);
    std::vector<std::size_t> starts{0};
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == ' ') starts.push_back(i + 1);
    }
    starts.push_back(text.size() + 1);
    std::vector<std::string> windows;
    for (std::size_t i = 0; i + 5 < starts.size(); ++i) {
        windows.push_back(text.substr(starts[i], starts[i + 5] - starts[i] - 1));
    }
    std::sort(windows.begin(), windows.end());
    windows.erase(std::unique(windows.begin(), windows.end()), windows.end());
    return windows;
}

struct Quality {
    std::size_t pairs{}, positives{}, lsh_found{}, missed{}, spurious{}, violations{}, wrong_clusters{};
    std::size_t lsh_candidates{}, lsh_matches{}, prefix_matches{};

    double candidate_precision() const {
        return lsh_candidates ? static_cast<double>(lsh_found) / lsh_candidates : 1.0;
    }
    double precision() const {
        return lsh_matches ? static_cast<double>(lsh_found) / lsh_matches : 1.0;
    }
    double recall() const {
        return positives ? static_cast<double>(lsh_found) / positives : 1.0;
    }
};

inline Quality evaluate(std::size_t families, trace_dedup::Config config = {}) {
    using namespace trace_dedup;
    const auto records = generate(families, false);
    const auto traces = views(records);
    const auto n = traces.size();
    std::vector<std::vector<std::string>> keys;
    for (const auto& trace : traces) keys.push_back(reference_keys(trace.text));

    Quality q;
    std::vector<int> hits(n * n, 0);
    const auto result = ClusterSplitter(config).split(traces, [&](const Match& match) {
        const auto a = std::min(match.left, match.right);
        const auto b = std::max(match.left, match.right);
        if (hits[a * n + b] != 0) ++q.spurious;
        hits[a * n + b] = match.source == Source::lsh ? 1 : 2;
    });
    const auto& stats = result.detection.stats;
    q.lsh_candidates = stats.lsh_candidates;
    q.lsh_matches = stats.lsh_matches;
    q.prefix_matches = stats.prefix_matches;
    q.violations = leaks(traces, result);
    std::vector<std::size_t> labels(n);
    std::iota(labels.begin(), labels.end(), std::size_t{0});
    std::vector<std::string> intersection;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            ++q.pairs;
            intersection.clear();
            const auto& a = keys[i];
            const auto& b = keys[j];
            std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(intersection));
            const double score = static_cast<double>(intersection.size()) /
                                 static_cast<double>(a.size() + b.size() - intersection.size());
            const auto hit = hits[i * n + j];
            if (score >= config.threshold) {
                ++q.positives;
                if (hit == 1) ++q.lsh_found;
                if (hit == 0) ++q.missed;
                if (result.partition[i] != result.partition[j]) ++q.violations;
                const auto old = labels[j];
                const auto replacement = labels[i];
                std::replace(labels.begin(), labels.end(), old, replacement);
            } else if (hit != 0) {
                ++q.spurious;
            }
        }
    }
    const auto& actual = result.detection.cluster_of;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if ((actual[i] == actual[j]) != (labels[i] == labels[j])) ++q.wrong_clusters;
        }
    }
    return q;
}

} // namespace synthetic
