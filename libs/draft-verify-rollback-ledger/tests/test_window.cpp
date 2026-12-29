#include "support.hpp"

namespace {

template<std::size_t Width>
void exercise_window() {
    using dvr::Status;
    test::Buffers<24, Width, 1> buffers;
    std::array<dvr::UndoEntry, 68> log{};
    dvr::SpecTransactionLedger ledger(buffers.storage(log), 1);
    constexpr auto high_bit = std::uint64_t{1} << 63;
    constexpr std::size_t length = 21;
    for (std::size_t keep = 0; keep <= length; ++keep) {
        CHECK(ledger.begin_round(keep) == Status::ok);
        for (std::size_t i = keep; i < length; ++i) {
            CHECK(ledger.append_step(high_bit + i, {}) == Status::ok);
        }
        CHECK(ledger.commit(keep == length ? 0 : 1) == Status::ok);
        const auto count = keep == length ? length : keep + 1;
        test::check_state(ledger, 1, 24);
        const auto draft = ledger.state().draft;
        CHECK(draft.seq_len == count);
        for (std::size_t i = 0; i < Width; ++i) {
            if (i >= count) {
                CHECK(draft.window[i] == 0);
            } else {
                const auto last = i + Width * ((count - 1 - i) / Width);
                CHECK(draft.window[i] == high_bit + last);
            }
        }
    }
}

} // namespace

int main() {
    ::exercise_window<1>();
    ::exercise_window<3>();
    ::exercise_window<5>();
}
