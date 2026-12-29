#include "support.hpp"

#include <numeric>
#include <random>

namespace {

void run(test::format type, std::size_t w, std::size_t dim, std::size_t rounds) {
    using namespace test;
    const auto k = std::min(w, std::size_t{32});
    constexpr std::uint64_t first = (std::uint64_t{1} << 54) + 1;
    ring r(w, dim, type, k, first);
    std::mt19937_64 random(0x9dc7962fULL + w + dim);
    history reference;
    test::append_committed(r, reference, w / 2);
    for (std::size_t round = 0; round < rounds; ++round) {
        const bool branch = round % 3 != 0;
        const auto length = static_cast<std::size_t>(random() % (k + 1));
        const auto keep = static_cast<std::size_t>(random() % (length + 1));
        history draft;
        std::vector<std::size_t> slots;
        std::vector<std::size_t> order(length);
        std::iota(order.begin(), order.end(), std::size_t{0});
        CHECK(r.begin_draft() == status::ok);
        for (std::size_t i = 0; i < length; ++i) {
            draft.emplace_back(r.row_bytes(), random());
            slots.push_back(r.next_slot());
            CHECK(r.append(draft.back().view()) == status::ok);
        }
        if (branch) {
            for (auto i = length; i > 1; --i) {
                std::swap(order[i - 1], order[static_cast<std::size_t>(random() % i)]);
            }
        }
        std::vector<std::size_t> accepted;
        for (std::size_t i = 0; i < keep; ++i) {
            accepted.push_back(slots[order[i]]);
            reference.push_back(draft[order[i]]);
        }
        CHECK((branch ? r.compact_accepted_branch(accepted) : r.rollback(keep))
              == status::ok);
        test::check_sequence(r, reference, first);
        if (round % 7 == 0) {
            test::append_committed(r, reference, 2);
        }
    }
    test::check_sequence(r, reference, first);
}

} // namespace

int main() {
    for (const auto type : {test::format::fp16, test::format::bf16, test::format::fp32}) {
        ::run(type, 1, 1, 100);
        ::run(type, 7, 17, 300);
        ::run(type, 37, 63, 500);
        ::run(type, 128, 513, 80);
        ::run(type, 1024, 2048, 12);
    }
}
