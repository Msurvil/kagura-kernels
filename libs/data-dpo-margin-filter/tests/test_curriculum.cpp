#include "support.hpp"

namespace test {

void refresh(dpo::Curriculum mode) {
    std::array<dpo::PreferencePair, 23> rows{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = test::row(i, static_cast<double>(i));
    }
    dpo::CurriculumScheduler schedule(rows.size(), {mode, 4, 1, 77});
    schedule.prepare(rows);
    std::array<std::size_t, 23> prior{}, updated{}, replay{};
    auto collect = [&](auto& target) {
        std::size_t pos = 0;
        for (std::size_t e = 0; e < 4; ++e) {
            const auto slice = schedule.epoch(e, std::span(target).subspan(pos));
            pos += slice.indices().size();
        }
        CHECK(pos == rows.size());
    };
    collect(prior);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i].logp_rejected = -static_cast<double>(rows.size() - i);
    }
    schedule.refresh(1, rows);
    collect(updated);
    CHECK(updated != prior);
    CHECK(std::equal(prior.begin(), prior.begin() + 6, updated.begin()));
    if (mode == dpo::Curriculum::EasyToHard) {
        CHECK(std::is_sorted(updated.begin() + 6, updated.end()));
    } else if (mode == dpo::Curriculum::HardMining) {
        CHECK(std::is_sorted(updated.rbegin(), updated.rend() - 6));
    }
    schedule.refresh(1, rows);
    collect(replay);
    CHECK(updated == replay);
    schedule.refresh(3, rows);
    collect(replay);
    CHECK(std::equal(updated.begin(), updated.begin() + 18, replay.begin()));
    std::sort(replay.begin(), replay.end());
    for (std::size_t i = 0; i < replay.size(); ++i) {
        CHECK(replay[i] == i);
    }
}

void exercise(dpo::Curriculum mode, std::size_t n, std::size_t epochs, std::size_t batch) {
    std::vector<dpo::PreferencePair> rows;
    for (std::size_t i = 0; i < n; ++i) {
        rows.push_back(test::row(i, static_cast<double>(i)));
    }
    dpo::CurriculumScheduler schedule(n, {mode, epochs, batch, 992});
    schedule.prepare(rows);
    std::vector<std::size_t> buffer(n);
    std::vector<bool> seen(n);
    std::size_t pos = 0;
    for (std::size_t e = 0; e < epochs; ++e) {
        const auto slice = schedule.epoch(e, buffer);
        CHECK(slice.indices().size() == n / epochs + (e < n % epochs));
        CHECK(slice.indices().size() == schedule.epoch_size(e));
        std::size_t consumed = 0;
        for (std::size_t b = 0; b < slice.batch_count(); ++b) {
            const auto chunk = slice.batch(b);
            CHECK(chunk.size() == std::min(batch, slice.indices().size() - consumed));
            std::array<int, 3> bands{};
            for (const auto index : chunk) {
                CHECK(index < n && !seen[index]);
                seen[index] = true;
                const auto rank = mode == dpo::Curriculum::HardMining ? index : n - index - 1;
                if (mode == dpo::Curriculum::BandedInterleaved) {
                    const auto first = (n + 2) / 3;
                    const auto second = (n + 1) / 3;
                    ++bands[rank < first ? 0 : (rank < first + second ? 1 : 2)];
                } else {
                    CHECK(rank >= pos && rank < pos + chunk.size());
                }
            }
            if (mode == dpo::Curriculum::BandedInterleaved) {
                for (std::size_t i = 0; i < chunk.size(); ++i) {
                    --bands[(pos + i) % 3];
                }
                CHECK(bands == std::array<int, 3>{});
            }
            pos += chunk.size();
            consumed += chunk.size();
        }
        CHECK(consumed == slice.indices().size());
    }
    CHECK(pos == n);
}

} // namespace test

int main() {
    for (auto mode : {dpo::Curriculum::EasyToHard, dpo::Curriculum::HardMining,
                      dpo::Curriculum::BandedInterleaved}) {
        test::refresh(mode);
        for (std::size_t n = 0; n < 60; ++n) {
            test::exercise(mode, n, 7, 4);
            test::exercise(mode, n, 1, 1);
            test::exercise(mode, n, 3, 17);
        }
    }
    std::array rows{test::row(0, 3.0, 20, 10), test::row(1, 2.0, 10, 10)};
    dpo::CurriculumScheduler adjusted(2, {dpo::Curriculum::EasyToHard, 1, 1, 0, {1.0, 0.25}});
    adjusted.prepare(rows);
    std::array<std::size_t, 2> buffer{};
    CHECK(adjusted.epoch(0, buffer).batch(0)[0] == 1);
}
