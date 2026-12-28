// SPDX-License-Identifier: MIT
#pragma once

#include "slab_io/slab_reader.hpp"

#include <cassert>
#include <vector>

namespace slab_io::detail {

// Only the coordinator updates the parent. Each worker owns one independent
// result and a non-overlapping range until its completion is reaped.
struct Slab {
    ReadReq request{};
    std::byte* buffer{};
    std::size_t head{};
    std::size_t remaining{};
    std::error_code error{};
    bool pending{};
};

struct Task {
    Slab* parent{};
    std::uint64_t offset{};
    std::byte* buffer{};
    std::size_t padded{};
    std::size_t transferred{};
    std::error_code error{};
};

inline std::size_t task_capacity(const ReaderOptions& options) noexcept {
    return options.buffer_count * options.sub_split;
}

// A fixed ring. Only targeted waits need to search or shift elements.
template<class T>
class Queue {
public:
    explicit Queue(std::size_t capacity) : items_(capacity) {}
    [[nodiscard]] std::size_t size() const noexcept { return count_; }

    void push(T* task) noexcept {
        assert(count_ < items_.size());
        at(count_++) = task;
    }
    T* pop() noexcept {
        if (!count_) return nullptr;
        T* task = at(0);
        first_ = (first_ + 1) % items_.size();
        --count_;
        return task;
    }
    T* remove(std::uint64_t id) noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            T* task = at(i);
            if (task->request.id != id) continue;
            if (!i) return pop();
            for (std::size_t j = i + 1; j < count_; ++j) at(j - 1) = at(j);
            --count_;
            return task;
        }
        return nullptr;
    }

private:
    T*& at(std::size_t i) noexcept { return items_[(first_ + i) % items_.size()]; }
    std::vector<T*> items_;
    std::size_t first_ = 0;
    std::size_t count_ = 0;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual Backend kind() const noexcept = 0;
    virtual std::size_t alignment() const noexcept { return sector_size; }
    virtual void submit(std::span<Task* const>) = 0;
    virtual Task* reap(bool wait) = 0;
    virtual std::uint64_t ticks() const noexcept { return 0; }
};

std::unique_ptr<Engine> make_mock(MockBackend mock, const ReaderOptions& options);
#ifdef _WIN32
std::unique_ptr<Engine> make_iocp(const std::filesystem::path& path, const ReaderOptions& options);
#endif
#ifdef __linux__
std::unique_ptr<Engine> make_linux(const std::filesystem::path& path, const ReaderOptions& options);
#ifdef SLAB_HAS_URING
std::unique_ptr<Engine> make_uring(int fd, const ReaderOptions& options);
#endif
#endif

} // namespace slab_io::detail
