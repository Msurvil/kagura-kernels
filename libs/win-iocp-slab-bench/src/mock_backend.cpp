// SPDX-License-Identifier: MIT
#include "engine.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace slab_io::detail {
namespace {

struct Event {
    Task* task;
    std::uint64_t due;
    std::uint64_t sequence;
    std::size_t limit;
};

class MockEngine final : public Engine {
public:
    MockEngine(MockBackend mock, const ReaderOptions& options)
        : mock_(mock), depth_(options.queue_depth), waiting_(task_capacity(options)) {
        active_.reserve(depth_);
    }
    Backend kind() const noexcept override { return Backend::mock; }
    std::uint64_t ticks() const noexcept override { return now_; }

    void submit(std::span<Task* const> tasks) override {
        for (auto* task : tasks) waiting_.push(task);
        dispatch();
    }

    Task* reap(bool wait) override {
        assert(!active_.empty());
        auto next = std::min_element(active_.begin(), active_.end(), [](const Event& a, const Event& b) {
            return a.due < b.due || (a.due == b.due && a.sequence < b.sequence);
        });
        if (now_ < next->due) {
            if (wait) now_ = next->due;
            else if (++now_ < next->due) return nullptr;
        }
        Task* task = next->task;
        const auto limit = next->limit;
        *next = active_.back();
        active_.pop_back();
        if (!task->error && task->offset < mock_.source.size()) {
            const auto start = static_cast<std::size_t>(task->offset);
            task->transferred = std::min({task->padded, mock_.source.size() - start, limit});
            std::memcpy(task->buffer, mock_.source.data() + start, task->transferred);
        }
        dispatch();
        return task;
    }

private:
    void dispatch() {
        while (waiting_.size() && active_.size() < depth_) {
            Task* task = waiting_.pop();
            const auto seq = sequence_++;
            const auto plan = mock_.schedule ? mock_.schedule(task->parent->request, seq)
                                             : MockPlan{4 - seq % 4, {}};
            task->error = plan.error;
            const auto room = std::numeric_limits<std::uint64_t>::max() - now_;
            active_.push_back({task, now_ + std::min(plan.delay_ticks, room), seq,
                               plan.max_bytes.value_or(task->padded)});
        }
    }

    MockBackend mock_;
    const std::size_t depth_;
    Queue<Task> waiting_;
    std::vector<Event> active_;
    std::uint64_t sequence_ = 0;
    std::uint64_t now_ = 0;
};

} // namespace

std::unique_ptr<Engine> make_mock(MockBackend mock, const ReaderOptions& options) {
    return std::make_unique<MockEngine>(mock, options);
}
} // namespace slab_io::detail
