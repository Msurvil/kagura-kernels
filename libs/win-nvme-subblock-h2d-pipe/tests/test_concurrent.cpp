#include "support.hpp"

#include <array>
#include <thread>

using namespace test;
using namespace std::chrono_literals;

static void exercise(StreamingOverlapPipeline& pipe, std::span<const std::byte> bytes) {
    constexpr auto chunk = min_chunk_size;
    std::array<std::thread, 4> producers;
    for (std::size_t p = 0; p < producers.size(); ++p) {
        producers[p] = std::thread([&, p] {
            for (std::size_t round = 0; round < 4; ++round) {
                std::array<RequestId, 4> ids{};
                std::vector<Reassembly> targets;
                targets.reserve(ids.size());
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const auto start = (p * 100019 + i * 37113 + round * 2049) % 701771;
                    const auto length = (i + 1) * 6 * chunk + round * 3077 + 41;
                    targets.emplace_back(start, length, chunk);
                    ids[i] = pipe.try_submit(start, length, Reassembly::copy, &targets.back());
                    CHECK(ids[i] != invalid_request);
                }
                for (auto i = ids.size(); i-- > 0;) {
                    targets[i].verify(ids[i], pipe.wait_request(ids[i]), bytes);
                }
            }
        });
    }
    for (auto& producer : producers) {
        producer.join();
    }
}

int main() {
    const auto data = pattern(3 * 1024 * 1024);
    TempFile file(data);
    StreamingOverlapPipeline native(file.path, {24, min_chunk_size});
    StreamingOverlapPipeline modeled(MemorySource{data, {4, 10us, 90us}}, {8, min_chunk_size});
    exercise(native, data);
    exercise(modeled, data);
}
