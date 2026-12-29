#include "check.hpp"

#include <algorithm>

int main() {
    using namespace draft_batch;
    constexpr std::array<Token, max_depth> tokens{11, 12, 13, 14, 15, 16, 17, 18};
    std::array<Request, max_requests> requests{};
    std::array<std::uint8_t, max_slots> flags{};
    std::array<Verdict, max_requests> live{};
    std::array<Verdict, max_requests> padded{};
    VerificationBatch batch;

    // Shrinking batches force every exposed pad to overwrite former live data.
    for (std::size_t m = max_slots; m != 0; --m) {
        const auto count = (m + 8) / 9;
        for (std::size_t i = 0; i < count; ++i) {
            const auto k = (std::min)(max_depth, m - 9 * i - 1);
            requests[i] = Request{static_cast<SequenceId>(i), 0, std::span{tokens}.first(k), true, 10};
        }
        CHECK(batch.pack(std::span{requests}.first(count)) == Status::ok);
        std::size_t width = 4;
        while (width < m && width < 64) {
            width *= 2;
        }
        CHECK(batch.size() == m);
        CHECK(batch.pad_to() == width);
        CHECK(batch.graph_count() == (m + width - 1) / width);
        CHECK(batch.padded_size() == batch.graph_count() * width);
        CHECK(batch.padded_size() <= max_slots);

        const auto view = batch.padded();
        CHECK(view.req_offsets.size() == count + 1);
        CHECK(view.req_offsets.back() == m);
        CHECK(view.flat_pos.size() == batch.padded_size());
        CHECK(view.flat_tokens.size() == batch.padded_size());
        CHECK(view.kv_write_slots.size() == batch.padded_size());
        CHECK(view.slot_to_req.size() == batch.padded_size());

        std::array<bool, max_slots> written{};
        for (std::size_t slot = 0; slot < batch.padded_size(); ++slot) {
            const auto address = view.kv_write_slots[slot];
            if (address == pad_slot) {
                CHECK(slot >= m);
                CHECK(view.slot_to_req[slot] == no_request);
                CHECK(view.flat_pos[slot] == 0 && view.flat_tokens[slot] == 0);
                continue;
            }
            CHECK(slot < m);
            const auto owner = static_cast<SequenceId>(address >> 32);
            const auto pos = static_cast<Position>(address);
            CHECK(owner == slot / 9 && owner == view.slot_to_req[slot]);
            CHECK(pos == slot % 9 && pos == view.flat_pos[slot]);
            CHECK(!written[owner * 9 + pos]);
            written[owner * 9 + pos] = true;
        }
        for (std::size_t i = 0; i < max_slots; ++i) {
            CHECK(written[i] == (i < m));
        }

        flags.fill(0);
        for (std::size_t i = 0; i < m; ++i) {
            flags[i] = static_cast<std::uint8_t>(i % 7 != 0);
        }
        CHECK(batch.unpack_verdicts(std::span{flags}.first(m), live) == Status::ok);
        std::ranges::fill(std::span{flags}.subspan(m), 0xff);
        CHECK(batch.unpack_verdicts(std::span{flags}.first(batch.padded_size()), padded) == Status::ok);
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(test::same_verdict(live[i], padded[i]));
        }
    }
}
