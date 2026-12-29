#include "support.hpp"

#include <array>
#include <limits>
#include <stdexcept>

using namespace test;
using namespace std::chrono_literals;

int main() {
    auto data = pattern(10 * min_chunk_size);
    const MemorySource source{data};
    for (std::size_t qd : {0u, 7u, 25u}) {
        expect_error<std::invalid_argument>([&] { StreamingOverlapPipeline pipe(source, {qd}); });
    }
    expect_error<std::invalid_argument>([&] { StreamingOverlapPipeline pipe(source, {8, 65537}); });
    for (auto model : {LatencyModel{0}, LatencyModel{25}, LatencyModel{1, -1us},
                       LatencyModel{1, 1us, -2us}, LatencyModel{1, 2h}}) {
        expect_error<std::invalid_argument>([&] { StreamingOverlapPipeline pipe(MemorySource{data, model}); });
    }
    CHECK(!StageCompletion{}.finish());
    for (auto qd : {min_queue_depth, max_queue_depth}) {
        StreamingOverlapPipeline pipe(source, {qd, min_chunk_size});
        CHECK(!pipe.ready(invalid_request));
        CHECK(pipe.wait_request(invalid_request).status == Status::invalid_id);
        expect_error<std::invalid_argument>([&] { (void)pipe.try_submit(0, 1, nullptr); });
        constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
        expect_error<std::overflow_error>([&] { (void)pipe.try_submit(limit, 1, discard); });
        std::array<RequestId, max_requests> ids;
        for (auto& id : ids) {
            id = pipe.try_submit(limit, 0, nullptr);
            CHECK(id != invalid_request && pipe.ready(id));
        }
        CHECK(pipe.try_submit(0, 1, discard) == invalid_request);
        for (auto id : ids) {
            const auto empty = pipe.wait_request(id);
            CHECK(empty.status == Status::ok && empty.staged == 0 && empty.blocks == 0);
            CHECK(!pipe.ready(id));
            CHECK(pipe.wait_request(id).status == Status::invalid_id);
            const auto reused = pipe.try_submit(1, 2, discard);
            CHECK(reused != invalid_request && reused != id);
            CHECK(pipe.wait_request(id).status == Status::invalid_id);
            CHECK(pipe.wait_request(reused).staged == 1);
        }
    }
}
