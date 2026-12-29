#include "check.hpp"
#include "nvme/plan.hpp"

#include <cstring>
#include <random>
#include <vector>

using namespace nvme;

int main() {
    constexpr std::size_t size = 8 * 1024 * kib;
    constexpr std::size_t longest = 700 * kib;
    constexpr auto guard = std::byte{0xe5};
    std::minstd_rand random(7543);
    std::vector<std::byte> source(size);
    for (auto& b : source) b = static_cast<std::byte>(random() % 256);
    std::array<ReadSpan, max_requests> requests{};
    std::array<Buffer, max_requests> outputs{};
    std::vector<std::byte> arena(max_requests * (longest + 2));

    for (unsigned trial = 0; trial < 320; ++trial) {
        const auto count = trial % max_requests + 1;
        auto batch = std::span(requests).first(count);
        auto buffers = std::span(outputs).first(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto length = random() % (longest + 1);
            batch[i] = {random() % (size - length + 1), length};
            if (i && random() % 7 == 0) batch[i] = batch[i - 1];
            if (random() % 13 == 0) batch[i].length = 0;
            auto* base = arena.data() + i * (longest + 2);
            std::fill_n(base, batch[i].length + 2, guard);
            buffers[i] = Buffer(base + 1, static_cast<std::size_t>(batch[i].length));
        }
        const Settings settings{8u + static_cast<unsigned>(random() % 17), split_sizes[random() % 4]};
        const auto gap = (random() % 160) * sector_bytes;
        ReadPlan plan;
        CHECK(ReadPlanBuilder(gap).build(batch, source.size(), settings, plan) == PlanError::none);
        CHECK(plan.settings() == settings && plan.request_count() == count);

        std::array<std::uint64_t, max_requests> progress{};
        std::uint64_t previous_end = 0, total = 0;
        std::uint32_t largest = 0;
        for (std::uint64_t j = 0; j < plan.command_count(); ++j) {
            const auto cmd = *plan.command(j);
            CHECK(cmd.offset >= previous_end && cmd.offset % sector_bytes == 0);
            CHECK(cmd.length && cmd.length <= settings.split_bytes && cmd.length % sector_bytes == 0);
            previous_end = cmd.offset + cmd.length;
            CHECK(previous_end <= size);
            largest = std::max(largest, cmd.length);
            total += cmd.length;
            unsigned pieces = 0;
            CHECK(plan.for_each_mapping(j, [&](Mapping m) {
                CHECK(m.request_index < count && m.length > 0);
                const auto request = batch[m.request_index];
                CHECK(m.destination_offset == progress[m.request_index]);
                CHECK(m.destination_offset + m.length <= request.length);
                CHECK(m.command_offset + m.length <= cmd.length);
                CHECK(cmd.offset + m.command_offset == request.offset + m.destination_offset);
                progress[m.request_index] += m.length;
                ++pieces;
            }));
            CHECK(pieces);
        }
        CHECK(plan.max_command_bytes() == largest && plan.physical_bytes() == total);

        // Simulate reverse completion order and compare against direct byte slices.
        for (auto j = plan.command_count(); j > 0; --j) {
            const auto cmd = *plan.command(j - 1);
            CHECK(plan.scatter(j - 1, std::span(source).subspan(cmd.offset, cmd.length), buffers));
        }
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(progress[i] == batch[i].length);
            CHECK(std::memcmp(buffers[i].data(), source.data() + batch[i].offset, buffers[i].size()) == 0);
            CHECK(buffers[i].data()[-1] == guard && buffers[i].data()[buffers[i].size()] == guard);
        }
    }
}
