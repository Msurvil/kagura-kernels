#include "check.hpp"

#include <algorithm>

int main() {
    using namespace draft_batch;
    std::array<Token, 3> a{7, -3, 0};
    std::array<Token, 2> b{31, 33};
    std::array requests{
        Request{42, 84, a, true, 5},
        Request{3, 7, {}, true, 12},
        Request{19, 84, b, true, 30},
        Request{7, 0, a, false, 9}
    };
    VerificationBatch batch;
    CHECK(batch.pack(requests) == Status::ok);
    CHECK(batch.size() == 9);
    CHECK(batch.request_count() == 4);
    CHECK(batch.pad_to() == 16);
    CHECK(batch.graph_count() == 1);

    a.fill(90);
    b.fill(91);
    requests.fill(Request{});
    const auto view = batch.live();
    constexpr std::array<Token, 9> tokens{5, 7, -3, 0, 12, 30, 31, 33, 9};
    constexpr std::array<Position, 9> pos{84, 85, 86, 87, 7, 84, 85, 86, 0};
    constexpr std::array<Offset, 5> offsets{0, 4, 5, 8, 9};
    constexpr std::array<RequestIndex, 9> owners{0, 0, 0, 0, 1, 2, 2, 2, 3};
    constexpr std::array<SequenceId, 4> ids{42, 3, 19, 7};
    CHECK(std::ranges::equal(view.flat_tokens, tokens));
    CHECK(std::ranges::equal(view.flat_pos, pos));
    CHECK(std::ranges::equal(view.req_offsets, offsets));
    CHECK(std::ranges::equal(view.slot_to_req, owners));
    CHECK(view.kv_write_slots.size() == batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const KvSlot address = ids[owners[i]] * (KvSlot{1} << 32) + pos[i];
        CHECK(view.kv_write_slots[i] == address);
        for (std::size_t j = 0; j < i; ++j) {
            CHECK(view.kv_write_slots[i] != view.kv_write_slots[j]);
        }
    }
}
