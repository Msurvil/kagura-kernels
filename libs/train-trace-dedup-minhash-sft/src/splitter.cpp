#include "trace_dedup/splitter.hpp"
#include "components.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace trace_dedup {
namespace {

using Index = std::size_t;

std::uint64_t total_weight(SplitOptions options) noexcept {
    return std::uint64_t{options.train} + options.validation + options.test;
}

Partition assign(std::string_view anchor, SplitOptions options) noexcept {
    const auto ticket = hash64(anchor, options.seed) % total_weight(options);
    if (ticket < options.train) return Partition::train;
    if (ticket - options.train < options.validation) return Partition::validation;
    return Partition::test;
}

void connect(std::span<const Trace> traces, std::string_view Trace::*field, detail::Components& groups) {
    std::unordered_map<std::string_view, Index> first;
    for (Index i = 0; i < traces.size(); ++i) {
        const auto key = traces[i].*field;
        if (key.empty()) continue;
        auto [position, inserted] = first.try_emplace(key, i);
        if (!inserted) groups.join(i, position->second);
    }
}

} // namespace

ClusterSplitter::ClusterSplitter(Config config, SplitOptions options)
    : detector_(config), options_(options) {
    if (total_weight(options) == 0) throw std::invalid_argument("all split weights are zero");
}

SplitResult ClusterSplitter::split(std::span<const Trace> traces, const MatchObserver& observe) const {
    SplitResult result;
    result.detection = detector_.detect(traces, observe);

    // Keep duplicate relationships distinct from placement constraints. Even
    // discarded traces can bridge projects or prompts in the original corpus.
    detail::Components groups(traces.size());
    result.representatives.reserve(result.detection.stats.clusters);
    for (Index i = 0; i < traces.size(); ++i) {
        const auto rep = result.detection.cluster_of[i];
        groups.join(i, rep);
        if (rep == i) result.representatives.push_back(i);
    }
    connect(traces, &Trace::project, groups);
    connect(traces, &Trace::prompt, groups);
    std::sort(result.representatives.begin(), result.representatives.end(),
              [&](Index a, Index b) { return traces[a].id < traces[b].id; });

    std::vector<Index> anchors(traces.size(), traces.size());
    for (Index i = 0; i < traces.size(); ++i) {
        auto& anchor = anchors[groups.find(i)];
        if (anchor == traces.size()) ++result.groups;
        if (anchor == traces.size() || traces[i].id < traces[anchor].id) anchor = i;
    }
    result.partition.resize(traces.size());
    for (Index i = 0; i < traces.size(); ++i) {
        if (anchors[i] != traces.size()) result.partition[i] = assign(traces[anchors[i]].id, options_);
    }
    for (Index i = 0; i < traces.size(); ++i) result.partition[i] = result.partition[groups.find(i)];
    return result;
}

} // namespace trace_dedup
