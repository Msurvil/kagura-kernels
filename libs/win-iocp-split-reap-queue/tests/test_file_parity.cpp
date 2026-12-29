#include "support.hpp"

using namespace test;

namespace {

struct Read {
    std::uint64_t offset{};
    std::size_t size{};
    std::array<std::byte, 4096> buffer;
    IoToken token;
    bool seen{};
};

using Batch = std::array<Read, 16>;

void submit_batch(SplitReapIoEngine& io, Lane lane, Batch& batch, unsigned round,
                  std::size_t length) {
    const std::array<std::uint64_t, 8> offsets{
        0, 17, 4095, length - 3, length, length + 1, (1ULL << 32) + 1, (1ULL << 40) + 77
    };
    for (std::size_t i = 0; i < batch.size(); ++i) {
        auto& read = batch[i];
        read.offset = i < offsets.size() ? offsets[i] : (round * 1097 + i * 137) % length;
        read.size = 1 + (round * 271 + i * 827) % read.buffer.size();
        read.buffer.fill(std::byte{0xee});
        const auto result = io.submit(lane, read.offset, std::span{read.buffer}.first(read.size));
        CHECK(result && result.token.lane == lane);
        read.token = result.token;
        read.seen = false;
    }
    std::array<std::byte, 1> extra{};
    CHECK(io.submit(lane, 0, extra).status == SubmitStatus::QueueFull);
}

void verify_batch(SplitReapIoEngine& io, Lane lane, Batch& batch, std::span<const std::byte> data) {
    for (std::size_t n = 0; n < batch.size(); ++n) {
        const auto result = receive(io, lane);
        CHECK(!result.error);
        const auto it = std::find_if(batch.begin(), batch.end(), [&](const Read& r) {
            return r.token == result.token;
        });
        CHECK(it != batch.end() && !it->seen);
        it->seen = true;
        const auto start = static_cast<std::size_t>(std::min<std::uint64_t>(it->offset, data.size()));
        const auto expected = data.subspan(start, std::min(it->size, data.size() - start));
        CHECK(result.bytes == expected.size());
        CHECK(std::equal(expected.begin(), expected.end(), it->buffer.begin()));
        const auto suffix = std::span{it->buffer}.subspan(result.bytes);
        CHECK(std::all_of(suffix.begin(), suffix.end(), [](auto b) { return b == std::byte{0xee}; }));
    }
}

} // namespace

int main() {
    const auto data = pattern(65537);
    TestFile file(data);
    Batch fg{}, bg{};
    SplitReapIoEngine native(file.path, {fg.size(), bg.size()});
    SplitReapIoEngine simulated(SimulatedDevice{data}, {fg.size(), bg.size()});
    for (auto* io : {&native, &simulated}) {
        for (unsigned round = 0; round < 32; ++round) {
            submit_batch(*io, Lane::Background, bg, round, data.size());
            submit_batch(*io, Lane::Foreground, fg, round + 5, data.size());
            verify_batch(*io, Lane::Foreground, fg, data);
            verify_batch(*io, Lane::Background, bg, data);
            CHECK(!io->reap_foreground() && !io->reap_background());
        }
    }
    TestFile empty({});
    SplitReapIoEngine zero(empty.path);
    expect(zero, zero.submit(Lane::Foreground, 0, fg[0].buffer), 0);

    bool rejected = false;
    try {
        SplitReapIoEngine missing(file.path.parent_path() / "missing");
    } catch (const std::system_error&) {
        rejected = true;
    }
    CHECK(rejected);
}
