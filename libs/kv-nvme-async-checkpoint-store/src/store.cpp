#include "index.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace kv {
using detail::Index;
using detail::Transfer;

struct Store::Impl {
    detail::Limits limits;
    detail::Files files;
    detail::Recovered state;
    bool failed = false;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::function<void()>> queue;
    bool stopping = false;
    std::thread coordinator;

    Impl(const std::filesystem::path& dir, Options options)
        : limits(options.max_disk_bytes), files(dir, options.direct_io),
          state(detail::recover(files, limits)), coordinator([this] { run(); }) {}

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_one();
        coordinator.join();
    }

    void run() {
        for (;;) {
            std::unique_lock lock(mutex);
            ready.wait(lock, [this] { return stopping || !queue.empty(); });
            if (queue.empty()) return;
            auto task = std::move(queue.front());
            queue.pop_front();
            lock.unlock();
            task();
        }
    }

    template<typename F> auto submit(F work) {
        using Task = std::packaged_task<std::invoke_result_t<F>()>;
        auto task = std::make_shared<Task>([this, fn = std::move(work)]() mutable {
            if (failed) throw std::runtime_error("indeterminate commit; reopen store for recovery");
            return fn();
        });
        auto result = task->get_future();
        {
            std::lock_guard lock(mutex);
            queue.emplace_back([task = std::move(task)] { (*task)(); });
        }
        ready.notify_one();
        return result;
    }

    void commit(Index next, std::span<const Transfer> writes = {}, std::span<std::byte> data = {}) {
        const auto record = next.encode();
        try {
            files.write_pages(writes, data); // includes data durability barrier
            if (state.records >= detail::max_wal_records ||
                state.valid_bytes + record.size() > 2 * limits.image_bytes) {
                // Publish a synced copy of the previous commit before appending.
                // A crash on either side of the rename sees the same live set.
                const auto base = state.index.encode();
                files.replace_wal(base);
                state.valid_bytes = base.size();
                state.records = 1;
            }
            files.append_wal(state.valid_bytes, record); // includes WAL durability barrier
            state.valid_bytes += record.size();
            ++state.records;
            state.index = std::move(next);
        } catch (...) {
            // A failed flush can still have persisted the record. Further slot
            // reuse must wait until recovery has resolved the on-disk outcome.
            failed = true;
            throw;
        }
    }

    Bytes get(const std::string& key) {
        auto& index = state.index;
        auto item = index.require(key);
        Bytes payload(item->slots.size() * page_size);
        std::vector<Transfer> reads;
        reads.reserve(item->slots.size());
        for (auto slot : item->slots)
            reads.push_back({slot, reads.size() * page_size, index.blocks.at(slot).id});
        files.read_pages(reads, payload);
        payload.resize(item->bytes);
        if (std::next(item) != index.lru.end()) {
            Index next = index;
            next.lru.splice(next.lru.end(), next.lru, next.require(key));
            commit(std::move(next));
        }
        return payload;
    }

    Stats stats() const {
        const auto& index = state.index;
        Stats result;
        result.checkpoints = index.lru.size();
        result.unique_pages = index.blocks.size();
        result.data_file_bytes = files.data_size();
        result.wal_bytes = state.valid_bytes;
        result.data_capacity_bytes = limits.slots * page_size;
        result.staging_bytes = index.staging_pages() * page_size;
        for (const auto& e : index.lru) {
            result.logical_bytes += e.bytes;
            result.references += e.slots.size();
        }
        return result;
    }
};

Store::Store(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Store::~Store() = default;
std::unique_ptr<Store> Store::open_and_recover(const std::filesystem::path& directory, Options options) {
    return std::unique_ptr<Store>(new Store(std::make_unique<Impl>(directory, options)));
}
std::future<void> Store::put(std::string key, Bytes payload, bool pinned) {
    return impl_->submit([p = impl_.get(), key = std::move(key), bytes = std::move(payload), pinned]() mutable {
        Index next = p->state.index;
        auto writes = next.insert(std::move(key), bytes, pinned, p->limits);
        p->commit(std::move(next), writes, bytes);
    });
}
std::future<Bytes> Store::get(std::string key) {
    return impl_->submit([p = impl_.get(), key = std::move(key)] { return p->get(key); });
}
std::future<void> Store::pin(std::string key, bool pinned) {
    return impl_->submit([p = impl_.get(), key = std::move(key), pinned] {
        Index next = p->state.index;
        auto item = next.require(key);
        if (item->pinned != pinned) {
            item->pinned = pinned;
            p->commit(std::move(next));
        }
    });
}
std::future<void> Store::erase(std::string key) {
    return impl_->submit([p = impl_.get(), key = std::move(key)] {
        Index next = p->state.index;
        next.remove(next.require(key));
        p->commit(std::move(next));
    });
}
std::future<Stats> Store::stats() {
    return impl_->submit([p = impl_.get()] { return p->stats(); });
}
} // namespace kv
