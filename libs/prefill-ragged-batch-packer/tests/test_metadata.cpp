#include "check.hpp"

#include <limits>

int main() {
    using ragged::index;
    using ragged::status;
    constexpr std::array<index, 6> lengths{0, 3, 0, 2, 1, 0};
    std::array<index, 7> cu{};
    std::array<index, 6> ids{}, pos{};
    CHECK(ragged::build_metadata(lengths, cu, ids, pos) == status::ok);
    CHECK(cu == std::array<index, 7>{0, 0, 3, 3, 5, 6, 6});
    CHECK(ids == std::array<index, 6>{1, 1, 1, 3, 3, 4});
    CHECK(pos == std::array<index, 6>{0, 1, 2, 0, 1, 0});
    for (std::size_t t = 0; t < ids.size(); ++t) {
        CHECK(cu[ids[t]] + pos[t] == static_cast<index>(t));
    }
    std::array<index, 7> offsets{};
    CHECK(ragged::build_offsets(lengths, offsets) == status::ok);
    CHECK(offsets == cu);

    const std::array<index, 3> empty{};
    cu.fill(-1);
    CHECK(ragged::build_metadata(empty, cu, {}, {}) == status::ok);
    CHECK(cu == std::array<index, 7>{0, 0, 0, 0, -1, -1, -1});
    cu[0] = 1;
    CHECK(ragged::build_metadata({}, cu, {}, {}) == status::ok);
    CHECK(cu[0] == 0);
    CHECK(ragged::build_offsets({}, {}) == status::buffer_too_short);

    constexpr auto limit = (std::numeric_limits<index>::max)();
    CHECK(ragged::build_offsets(std::array<index, 2>{limit, 0}, cu) == status::ok);
    CHECK(cu[2] == limit);
    const auto saved = cu;
    CHECK(ragged::build_offsets(std::array<index, 2>{limit, 1}, cu) == status::overflow);
    CHECK(ragged::build_metadata(std::array<index, 2>{1, -1}, cu, ids, pos)
          == status::invalid_length);
    CHECK(ragged::build_metadata(lengths, std::span(cu).first(6), ids, pos)
          == status::buffer_too_short);
    ids.fill(-1);
    pos.fill(-2);
    CHECK(ragged::build_metadata(lengths, cu, ids, std::span(pos).first(5))
          == status::buffer_too_short);
    CHECK(ragged::build_metadata(lengths, cu, {}, pos) == status::buffer_too_short);
    CHECK(cu == saved);
    for (index v : ids) CHECK(v == -1);
    for (index v : pos) CHECK(v == -2);
}
