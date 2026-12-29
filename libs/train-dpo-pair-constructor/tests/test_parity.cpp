#include <dpo/jsonl.hpp>

#include "check.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>

namespace {
using namespace dpo;
using Key = std::tuple<std::string_view, std::string_view, std::string_view>;

// Independent ordered-pair enumeration. The fixture has no aliases or verifier labels.
void compare(std::span<const Candidate> rows, const Config& c, const DatasetView& data) {
    std::map<Key, double> expected;
    std::map<std::string_view, double> mass;
    for (const auto& a : rows) {
        for (const auto& b : rows) {
            if (a.prompt_hash != b.prompt_hash || a.score <= b.score ||
                a.score - b.score < c.min_margin) {
                continue;
            }
            const double distance = std::abs(double(a.length) - b.length);
            if (distance > c.max_len_bias * std::max(a.length, b.length)) {
                continue;
            }
            mass[a.prompt_hash] += a.score - b.score;
            expected[{a.prompt_hash, a.id, b.id}] = a.score - b.score;
        }
    }
    CHECK(data.pairs.size() == expected.size());
    CHECK(data.diagnostics.covered_prompts == mass.size());
    long double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    for (const Pair& p : data.pairs) {
        const Key key{p.chosen->prompt_hash, p.chosen->id, p.rejected->id};
        CHECK(expected.contains(key));
        CHECK(near(p.weight, expected.at(key) / mass.at(p.chosen->prompt_hash)));
        expected.erase(key);
        const long double a = p.chosen->length;
        const long double b = p.rejected->length;
        x += a;
        y += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    CHECK(expected.empty());
    const long double n = data.pairs.size();
    const auto correlation = (n * xy - x * y) / std::sqrt((n * xx - x * x) * (n * yy - y * y));
    CHECK(near(data.diagnostics.length_correlation, static_cast<double>(correlation)));
}

auto snapshot(const DatasetView& data, const Config& config) {
    std::ostringstream train, validation;
    write_jsonl(data.pairs, train, validation);
    std::map<std::string_view, Split> splits;
    std::map<std::string_view, std::size_t> counts;
    std::set<Key> keys;
    for (const auto& p : data.pairs) {
        const auto hash = p.chosen->prompt_hash;
        CHECK(hash == p.rejected->prompt_hash);
        CHECK(p.chosen->id != p.rejected->id);
        CHECK(p.chosen->score > p.rejected->score);
        CHECK(p.margin() >= config.min_margin);
        CHECK(length_bias(p.chosen->length, p.rejected->length) <= config.max_len_bias);
        CHECK(++counts[hash] <= config.max_pairs_per_prompt);
        CHECK(keys.emplace(hash, p.chosen->id, p.rejected->id).second);
        CHECK(splits.emplace(hash, p.split).first->second == p.split);
    }
    CHECK(!train.str().empty() && !validation.str().empty());
    const auto& d = data.diagnostics;
    return std::tuple{train.str(), validation.str(), d.length_correlation,
                      d.mean_length_bias, d.margin_histogram};
}
} // namespace

int main() {
    std::mt19937 random(913);
    std::array<std::string, 50> names;
    for (std::size_t i = 0; i < names.size(); ++i) {
        names[i] = std::to_string(i);
    }
    std::array<Candidate, 450> rows{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = {names[i / 9], names[i % 9], names[i % 9],
                   static_cast<double>(random() % 17) / 8, std::uint32_t(random() % 51)};
    }
    Builder b;
    Config c{.strategy = Strategy::AllValidMargins, .min_margin = 0.25,
             .max_len_bias = 0.5, .max_pairs_per_prompt = 36, .validation_fraction = 0.2};
    compare(rows, c, b.build(rows, c));
    c.max_pairs_per_prompt = 4;
    for (auto mode : {Strategy::BestVsWorst, Strategy::BestVsHardNegative,
                      Strategy::AllValidMargins}) {
        c.strategy = mode;
        const auto reference = snapshot(b.build(rows, c), c);
        for (int trial = 0; trial < 12; ++trial) {
            std::shuffle(rows.begin(), rows.end(), random);
            CHECK(snapshot(b.build(rows, c), c) == reference);
        }
    }
}
