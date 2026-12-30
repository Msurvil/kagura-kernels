#include "support.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tp = traj_packer;

namespace stream_test {

constexpr std::size_t count = 173;
constexpr std::size_t window = 13;

std::uint32_t length(std::size_t index) {
    return static_cast<std::uint32_t>(16 + (index * 971) % 4081);
}

bool reject(std::size_t index) {
    return index % 7 == 2 || index % 5 == 0;
}

std::uint64_t id(std::size_t index) {
    return index % 4;
}

tp::Audit run(checks::Recorder& recorder) {
    tp::Config config;
    config.window_size = window;
    tp::Pipeline pipeline(config, recorder);
    for (std::size_t i = 0; i < count; ++i) {
        checks::Record record(stream_test::length(i), i);
        record.id = stream_test::id(i);
        if (i % 7 == 2) record.blocks.clear();
        if (i % 5 == 0) record.outcomes = {tp::Outcome::failed};
        const auto good_before = recorder.good.size();
        const auto bad_before = recorder.bad.size();
        pipeline.push(record.view());
        CHECK(recorder.good.size() == good_before + !stream_test::reject(i));
        CHECK(recorder.bad.size() == bad_before + stream_test::reject(i));
        if (recorder.good.size() < window) CHECK(recorder.bins.empty());
        if (recorder.good.size() >= window) CHECK(!recorder.bins.empty());
        std::fill(record.tokens.begin(), record.tokens.end(), 0u);
    }
    const auto result = pipeline.finish();
    CHECK(result == pipeline.finish());
    checks::throws<std::logic_error>([&] { pipeline.push({}); });
    return result;
}

struct FailingSink final : checks::Recorder {
    void packed(const tp::PackedBin&) override { throw std::runtime_error("sink stopped"); }
};

} // namespace stream_test

int main() {
    checks::Recorder first;
    checks::Recorder second;
    const auto audit = stream_test::run(first);
    const auto again = stream_test::run(second);
    CHECK(first.good == second.good && first.bad == second.bad && first.bins == second.bins);
    CHECK(audit == again && audit.json() == again.json() && audit.markdown() == again.markdown());
    CHECK(audit.input_count == stream_test::count);
    CHECK(audit.accepted_count == first.good.size() && audit.rejected_count() == first.bad.size());
    CHECK(audit.bin_count == first.bins.size());

    std::array<bool, stream_test::count> seen{};
    std::uint64_t emitted = 0;
    for (const auto& bin : first.bins) {
        CHECK(bin.prefix.size() == bin.sources.size() + 1 && bin.prefix.front() == 0);
        CHECK(bin.prefix.back() <= 4096);
        for (std::size_t d = 0; d < bin.sources.size(); ++d) {
            const auto index = static_cast<std::size_t>(bin.sources[d].input_index);
            CHECK(index < seen.size() && !seen[index] && !stream_test::reject(index));
            CHECK(bin.sources[d].id == stream_test::id(index));
            seen[index] = true;
            const auto begin = bin.prefix[d];
            CHECK(bin.prefix[d + 1] - begin == stream_test::length(index));
            for (auto j = begin; j < bin.prefix[d + 1]; ++j) {
                CHECK(bin.input[j] == index * 100000 + j - begin);
                CHECK(bin.positions[j] == j - begin && bin.docs[j] == static_cast<std::int32_t>(d));
                CHECK(bin.loss[j] == (j != begin));
            }
        }
        emitted += bin.prefix.back();
    }
    for (std::size_t i = 0; i < seen.size(); ++i) CHECK(seen[i] != stream_test::reject(i));
    CHECK(emitted == audit.accepted_tokens);

    stream_test::FailingSink failing;
    tp::Pipeline pipeline({{}, 2}, failing);
    pipeline.push(checks::Record(24).view());
    checks::throws<std::runtime_error>([&] { (void)pipeline.finish(); });
    checks::throws<std::logic_error>([&] { (void)pipeline.finish(); });
    return 0;
}
