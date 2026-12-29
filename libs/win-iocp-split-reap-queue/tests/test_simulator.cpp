#include "support.hpp"

using namespace test;

static std::error_code inject(void*, IoToken token) noexcept {
    if (token.lane == Lane::Background && token.sequence % 4 == 1) {
        return std::make_error_code(std::errc::io_error);
    }
    return {};
}

int main() {
    const auto data = pattern(257);
    std::array<std::byte, 64> fg{}, bg{};
    SplitReapIoEngine io(SimulatedDevice{data, inject}, {1, 1});
    for (std::uint64_t n = 1; n <= 512; ++n) {
        const auto offset = static_cast<std::size_t>((n * 31) % 290);
        const auto bytes = offset >= data.size() ? 0 : std::min(fg.size(), data.size() - offset);
        fg.fill(std::byte{0xab});
        bg = fg;
        auto prefetch = io.submit(Lane::Background, offset, bg);
        auto demand = io.submit(Lane::Foreground, offset, fg);
        CHECK(prefetch && prefetch.token == IoToken{Lane::Background, n});
        CHECK(demand && demand.token == IoToken{Lane::Foreground, n});
        expect(io, demand, bytes);
        for (std::size_t i = 0; i < fg.size(); ++i) {
            CHECK(fg[i] == (i < bytes ? data[i + offset] : std::byte{0xab}));
        }
        const auto result = receive(io, Lane::Background);
        CHECK(result.token == prefetch.token);
        if (n % 4 == 1) {
            CHECK(result.error == std::errc::io_error && result.bytes == 0);
            CHECK(std::all_of(bg.begin(), bg.end(), [](auto b) { return b == std::byte{0xab}; }));
        } else {
            CHECK(!result.error && result.bytes == bytes && fg == bg);
        }
    }
    SplitReapIoEngine empty(SimulatedDevice{});
    expect(empty, empty.submit(Lane::Foreground, 0, fg), 0);
}
