#include "common.hpp"

#include <barrier>
#include <thread>

int main() {
    constexpr unsigned count = 8;
    for (const auto tiers : {4u, 16u}) {
        const auto data = test::make_map(64, 256, tiers).serialize();
        const auto map = fpm::FixedPrecisionMap::deserialize(data);
        const auto digest = map.fingerprint();
        std::barrier start(count);
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < count; ++t) {
            threads.emplace_back([&, t] {
                std::array<fpm::Expert, 64> keys{};
                std::array<fpm::Tier, 64> result{};
                const auto mode = t % 2 ? fpm::BatchBackend::scalar : fpm::BatchBackend::automatic;
                start.arrive_and_wait();
                for (unsigned round = 0; round < 2000; ++round) {
                    for (unsigned i = 0; i < keys.size(); ++i) {
                        keys[i] = {(i + round + t) % 64, (i * 31 + 7 * round + t) % 256};
                    }
                    REQUIRE(map.lookup_batch(keys, result, mode));
                    for (unsigned i = 0; i < keys.size(); ++i) {
                        const auto [layer, id] = keys[i];
                        const auto tier = test::reference(layer, id, tiers);
                        REQUIRE(result[i] == tier);
                        REQUIRE(map.lookup(layer, id) == tier);
                    }
                    REQUIRE(map.fingerprint() == digest);
                }
            });
        }
        for (auto& reader : threads) {
            reader.join();
        }
        REQUIRE(map.serialize() == data);
    }
}
