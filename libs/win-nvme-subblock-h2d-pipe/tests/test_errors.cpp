#include "support.hpp"

using namespace test;

static StageResult fail_some(void* context, const StageView& view, StageCompletion done) {
    ++*static_cast<std::size_t*>(context);
    switch (view.block.index) {
    case 0:
        throw 42;
    case 2:
        return StageResult::failed;
    case 5:
        CHECK(done.finish(false));
        return StageResult::deferred;
    default:
        return StageResult::complete;
    }
}

static StageResult count_copies(void* context, const StageView&, StageCompletion) {
    ++*static_cast<std::size_t*>(context);
    return StageResult::complete;
}

int main() {
    const auto data = pattern(13 * min_chunk_size + 1);
    std::size_t calls = 0;
    {
        StreamingOverlapPipeline pipe(MemorySource{data}, {8, min_chunk_size});
        const auto bad = pipe.try_submit(0, data.size(), fail_some, &calls);
        auto result = pipe.wait_request(bad);
        CHECK(result.status == Status::stage_error);
        CHECK(result.staged == 11 && result.blocks == 14 && calls == 14);

        calls = 0;
        const auto partial = pipe.try_submit(0, data.size() + min_chunk_size, count_copies, &calls);
        result = pipe.wait_request(partial);
        CHECK(result.status == Status::short_read);
        CHECK(result.blocks == 15 && result.staged == 13 && calls == 13);

        // Destruction drains both current and still unissued blocks.
        calls = 0;
        CHECK(pipe.try_submit(0, data.size(), count_copies, &calls) != invalid_request);
    }
    CHECK(calls == 14);
}
