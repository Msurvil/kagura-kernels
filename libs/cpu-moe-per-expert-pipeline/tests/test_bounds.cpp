#include "check.hpp"
#include "moe/projections.hpp"

#include <array>
#include <limits>

namespace {

void unused(void*, moe::Tile) noexcept { test::check(false); }

} // namespace

int main() {
    test::rejects([] { moe::Pool pool(0); });
    test::rejects([] { moe::Pool pool(moe::max_workers + 1); });
    moe::Pool pool(2);
    const moe::Batch valid{1, 1, 1, 1};
    const moe::Batch invalid[] = {
        {0, 1, 1, 1}, {17, 1, 1, 1}, {1, 0, 1, 1}, {1, 9, 1, 1},
        {1, 1, 0, 1}, {1, 1, 1, 0}, {16, 8, moe::max_tiles + 1, 1},
        {16, 8, 1, (std::numeric_limits<unsigned>::max)()}};
    for (auto b : invalid) {
        test::rejects([&] { pool.run({b, nullptr, unused, unused}); });
    }
    moe::Batch{16, 8, moe::max_tiles, moe::max_tiles}.validate();
    test::rejects([&] { pool.run({valid, nullptr, nullptr, unused}); });
    test::rejects([&] { pool.run({valid, nullptr, unused, nullptr}); });
    test::rejects([&] {
        pool.run({valid, nullptr, unused, unused}, static_cast<moe::Schedule>(9));
    });

    float weights[4]{}, hidden[4]{}, output[4]{};
    const moe::Shape shape{2, 2, 2, 2, 2};
    const moe::ExpertView v{2, weights, weights, weights, weights, hidden, output};
    test::rejects([&] { moe::Projections p(shape, {}); });
    test::rejects([&] { moe::Projections p(shape, std::array<moe::ExpertView, 17>{}); });
    const moe::Shape bad[] = {{2, 0, 2, 1, 1}, {2, 2, 0, 1, 1}, {2, 2, 2, 0, 1}, {2, 2, 2, 1, 0}};
    for (auto s : bad) {
        test::rejects([&] { moe::Projections p(s, {&v, 1}); });
    }
    for (int i = 0; i < 8; ++i) {
        auto bad_view = v;
        switch (i) {
        case 0: bad_view.input_width = 0; break;
        case 1: bad_view.input = bad_view.input.first(3); break;
        case 2: bad_view.gate = bad_view.gate.first(3); break;
        case 3: bad_view.up = bad_view.up.first(3); break;
        case 4: bad_view.down = bad_view.down.first(3); break;
        case 5: bad_view.hidden = bad_view.hidden.first(3); break;
        case 6: bad_view.output = bad_view.output.first(3); break;
        case 7: bad_view.input_width = (std::numeric_limits<unsigned>::max)(); break;
        }
        test::rejects([&] { moe::Projections p(shape, {&bad_view, 1}); });
    }
}
