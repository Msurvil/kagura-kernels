#include "check.hpp"

#include <algorithm>

int main() {
    using namespace draft_batch;
    VerificationBatch batch;
    std::array<Verdict, 1> result{};
    CHECK(batch.live().req_offsets.size() == 1);
    CHECK(batch.size() == 0 && batch.padded_size() == 0);
    CHECK(batch.unpack_verdicts({}, result) == Status::empty_batch);

    constexpr Position last = (std::numeric_limits<Position>::max)();
    constexpr std::array<Token, 9> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::array requests{Request{last, last - 9, std::span{tokens}.first(8), true, -1}};
    CHECK(batch.pack(requests, (std::numeric_limits<std::size_t>::max)()) == Status::ok);
    CHECK(batch.live().kv_write_slots.back() == pad_slot - 1);

    std::array<Request, 65> too_many{};
    CHECK(batch.pack({}) == Status::invalid_request_count);
    CHECK(batch.pack(too_many) == Status::invalid_request_count);
    CHECK(batch.pack(requests, 0) == Status::insufficient_budget);
    CHECK(batch.pack(std::span{too_many}.first(2)) == Status::duplicate_sequence);
    requests[0].draft_tokens = tokens;
    CHECK(batch.pack(requests) == Status::invalid_depth);
    requests[0].draft_tokens = std::span{tokens}.first(2);
    constexpr std::array<std::uint16_t, 2> excessive{10001, 50};
    constexpr std::array<std::uint16_t, 2> rising{50, 51};
    requests[0].prefix_bps = excessive;
    CHECK(batch.pack(requests) == Status::invalid_forecast);
    requests[0].prefix_bps = rising;
    CHECK(batch.pack(requests) == Status::invalid_forecast);
    requests[0].prefix_bps = std::span{rising}.first(1);
    CHECK(batch.pack(requests, 1) == Status::invalid_forecast);
    requests[0].prefix_bps = {};
    requests[0].base_pos = last - 2;
    CHECK(batch.pack(requests) == Status::position_overflow);
    requests[0].base_pos = last;
    CHECK(batch.pack(requests, 1) == Status::position_overflow);

    // All failed packs preserved the initial nine-slot batch.
    CHECK(batch.size() == 9 && batch.request_count() == 1);
    std::array<std::uint8_t, 17> flags{};
    flags.fill(1);
    result[0].seq_id = 42;
    for (const auto size : {0U, 8U, 10U, 15U, 17U}) {
        CHECK(batch.unpack_verdicts(std::span{flags}.first(size), result) == Status::invalid_flag_count);
        CHECK(result[0].seq_id == 42);
    }
    CHECK(batch.unpack_verdicts(std::span{flags}.first(9), {}) == Status::insufficient_output);
    CHECK(batch.unpack_verdicts(std::span{flags}.first(9), result) == Status::ok);
    CHECK(test::same_verdict(result[0], Verdict{last, last, 0, 9, {-1, 1, 2, 3, 4, 5, 6, 7, 8}}));

    requests[0].base_pos = last - 2;
    CHECK(batch.pack(requests, 2) == Status::ok);
    CHECK(batch.unpack_verdicts(std::span{flags}.first(2), result) == Status::ok);
    CHECK(test::same_verdict(result[0], Verdict{last, last, 0, 2, {-1, 1}}));

    std::array<Request, max_requests> full{};
    for (std::size_t i = 0; i < full.size(); ++i) {
        full[i] = Request{static_cast<SequenceId>(i), 0, std::span{tokens}.first(8), true, 10};
    }
    CHECK(batch.pack(full) == Status::ok);
    CHECK(batch.size() == 576 && batch.padded_size() == 576 && batch.graph_count() == 9);
    CHECK(batch.pack(full, 63) == Status::insufficient_budget);
    CHECK(batch.pack(full, 64) == Status::ok);
    CHECK(batch.size() == 64 && batch.pad_to() == 64 && batch.graph_count() == 1);
    CHECK(std::ranges::all_of(batch.live().flat_tokens, [](Token token) { return token == 10; }));
}
