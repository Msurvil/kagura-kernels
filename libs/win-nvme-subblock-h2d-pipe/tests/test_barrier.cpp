#include "support.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace test;

struct Held {
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t count = 0;
    std::array<StageView, 9> views{};
    std::array<StageCompletion, 9> tokens{};

    static StageResult hold(void* context, const StageView& view, StageCompletion done) {
        auto& self = *static_cast<Held*>(context);
        std::lock_guard lock(self.mutex);
        CHECK(self.count < self.views.size());
        self.views[self.count] = view;
        self.tokens[self.count++] = done;
        self.cv.notify_one();
        return StageResult::deferred;
    }

    void await_count(std::size_t n) {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return count >= n; });
        CHECK(count == n);
    }

    void check_bytes(std::size_t i, std::span<const std::byte> source) const {
        const auto& view = views[i];
        CHECK(view.block.index == i);
        CHECK(std::equal(view.bytes.begin(), view.bytes.end(),
                         source.subspan(i * min_chunk_size).begin()));
    }
};

struct Early {
    std::mutex mutex;
    std::condition_variable cv;
    bool finished = false;
    bool can_return = false;

    static StageResult signal(void* context, const StageView&, StageCompletion token) {
        auto& self = *static_cast<Early*>(context);
        CHECK(token.finish());
        CHECK(!token.finish());
        std::unique_lock lock(self.mutex);
        self.finished = true;
        self.cv.notify_one();
        self.cv.wait(lock, [&] { return self.can_return; });
        return StageResult::deferred;
    }
};

int main() {
    const auto bytes = pattern(9 * min_chunk_size);
    StreamingOverlapPipeline pipe(MemorySource{bytes}, {8, min_chunk_size});
    Held held;
    const auto id = pipe.try_submit(0, bytes.size(), Held::hold, &held);
    held.await_count(8);
    CHECK(!pipe.ready(id));
    std::atomic<bool> returned = false;
    std::thread waiter([&] {
        auto result = pipe.wait_request(id);
        CHECK(result.status == Status::ok && result.blocks == 9 && result.staged == 9);
        returned = true;
    });

    held.check_bytes(3, bytes);
    const auto* previous = held.views[3].bytes.data();
    CHECK(held.tokens[3].finish());
    held.await_count(9);
    CHECK(held.views[8].bytes.data() == previous);
    CHECK(!held.tokens[3].finish(false));

    // Another parent must be able to finish while this one owns buffers.
    const auto next = pipe.try_submit(1, 137, discard);
    for (std::size_t i = 8; i > 0; --i) {
        if (i != 3) {
            held.check_bytes(i, bytes);
            CHECK(held.tokens[i].finish());
        }
    }
    CHECK(pipe.wait_request(next).status == Status::ok);
    CHECK(!returned && !pipe.ready(id));
    held.check_bytes(0, bytes);
    CHECK(held.tokens[0].finish());
    waiter.join();
    CHECK(returned);
    CHECK(!held.tokens[0].finish());

    Early early;
    auto early_id = pipe.try_submit(2, 51, Early::signal, &early);
    {
        std::unique_lock lock(early.mutex);
        early.cv.wait(lock, [&] { return early.finished; });
        CHECK(!pipe.ready(early_id));
        early.can_return = true;
    }
    early.cv.notify_one();
    CHECK(pipe.wait_request(early_id).staged == 1);

    Held failed;
    const auto failed_id = pipe.try_submit(0, 1, Held::hold, &failed);
    failed.await_count(1);
    // The next dispatch proves that hold() has returned before finish(false).
    const auto fence = pipe.try_submit(0, 1, discard);
    CHECK(pipe.wait_request(fence).status == Status::ok);
    CHECK(failed.tokens[0].finish(false));
    const auto failure = pipe.wait_request(failed_id);
    CHECK(failure.status == Status::stage_error && failure.staged == 0);
}
