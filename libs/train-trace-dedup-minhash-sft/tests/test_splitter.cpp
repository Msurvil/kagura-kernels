#include "check.hpp"
#include "trace_dedup/splitter.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>

using namespace trace_dedup;

using Assignment = std::map<std::string_view, std::pair<Partition, std::string_view>>;

Assignment by_id(std::span<const Trace> input, const SplitResult& result) {
    Assignment answer;
    for (std::size_t i = 0; i < input.size(); ++i) {
        answer[input[i].id] = {result.partition[i], input[result.detection.cluster_of[i]].id};
    }
    return answer;
}

int main() {
    std::vector<Trace> input{
        {"a", "foo", 1, "repo", "task"},
        {"z", "foo # same", 10},
        {"d", "bar", 1, "repo", "other"},
        {"k", "baz", 3, "", "other"},
        {"p", "qux", -1, "", "task"},
        {"e", "quux", 0, "task"}, // Project and prompt namespaces are separate.
        {"c", "stuff"},
        {"r", "more"},
    };
    const ClusterSplitter splitter;
    const auto base = splitter.split(input);
    CHECK(base.groups == 4);
    CHECK(base.representatives == std::vector<std::size_t>{6, 2, 5, 3, 4, 7, 1});
    CHECK(base.detection.cluster_of[0] == 1);
    for (std::size_t i = 0; i < 5; ++i) CHECK(base.partition[i] == Partition::train);
    CHECK(base.partition[5] == Partition::validation);
    CHECK(base.partition[6] == Partition::test);
    CHECK(base.partition[7] == Partition::train);
    const auto expected = by_id(input, base);
    std::reverse(input.begin(), input.end());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto result = splitter.split(input);
        CHECK(by_id(input, result) == expected);
        std::rotate(input.begin(), input.begin() + 1, input.end());
    }
    const auto one_side = ClusterSplitter({}, {0, 0, 1}).split(input);
    for (auto partition : one_side.partition) CHECK(partition == Partition::test);

    std::array<std::string, 500> ids;
    std::vector<Trace> many;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = std::to_string(i);
        many.push_back({ids[i], ids[i]});
    }
    const auto first = ClusterSplitter({}, {6, 2, 2, 42}).split(many);
    const auto second = ClusterSplitter({}, {6, 2, 2, 77}).split(many);
    CHECK(first.groups == ids.size());
    CHECK(first.partition != second.partition);
    for (auto side : {Partition::train, Partition::validation, Partition::test}) {
        const auto n = std::count(first.partition.begin(), first.partition.end(), side);
        CHECK(side == Partition::train ? (n >= 250 && n <= 350) : (n >= 65 && n <= 135));
    }
}
