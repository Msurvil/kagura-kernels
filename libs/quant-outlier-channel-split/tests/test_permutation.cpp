#include "check.hpp"
#include "ocs/channels.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

int main() {
    std::mt19937 rng(77);
    for (std::size_t d = 1; d <= 11; ++d) {
        std::vector<float> data(3 * d);
        for (auto& v : data) v = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
        data[0] = -0.f;
        data[1] = std::bit_cast<float>(0x7fc0abcdu);
        for (unsigned mask = 0; mask < (1u << d); ++mask) {
            std::vector<std::uint32_t> selected;
            for (auto j = d; j-- > 0;)
                if (mask & (1u << j)) selected.push_back(static_cast<std::uint32_t>(j));

            const ocs::Channels map(d, selected);
            const auto out = map.outlier_indices(), bulk = map.bulk_indices();
            CHECK(map.columns() == d && out.size() == selected.size());
            CHECK(std::ranges::is_sorted(out) && std::ranges::is_sorted(bulk));
            std::vector<int> visits(d);
            for (auto j : out) {
                CHECK(j < d && (mask & (1u << j)));
                ++visits[j];
            }
            for (auto j : bulk) {
                CHECK(j < d && !(mask & (1u << j)));
                ++visits[j];
            }
            for (auto count : visits) CHECK(count == 1);

            std::vector<float> a(3 * out.size()), b(3 * bulk.size()), restored(data.size());
            ocs::split_channels(map, data, a, b);
            for (std::size_t i = 0; i < 3; ++i) {
                for (std::size_t j = 0; j < out.size(); ++j)
                    CHECK(std::memcmp(&a[i * out.size() + j], &data[i * d + out[j]], 4) == 0);
                for (std::size_t j = 0; j < bulk.size(); ++j)
                    CHECK(std::memcmp(&b[i * bulk.size() + j], &data[i * d + bulk[j]], 4) == 0);
            }
            ocs::restore_channels(map, a, b, restored);
            CHECK(std::memcmp(data.data(), restored.data(), data.size() * sizeof(float)) == 0);
        }
    }
}
