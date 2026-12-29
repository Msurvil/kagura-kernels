#include "internal.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace mxpack::detail {
namespace {

class Reader {
    std::ifstream file_;
    std::size_t current_ = max_shards;
    u64 position_ = 0;
public:
    void read(const Plan& plan, std::size_t file, u64 offset, Bytes dst) {
        if (current_ != file) {
            file_ = std::ifstream(plan.shards[file].path, std::ios::binary);
            require(bool(file_), "could not open input shard");
            current_ = file;
            position_ = 0;
        }
        if (position_ != offset) seek_read(file_, offset);
        read_all(file_, dst);
        position_ = add(offset, dst.size());
    }
};

struct Slot {
    Bytes storage;
    std::size_t entry = 0;
    u64 first = 0;
    std::size_t blocks = 0;
    View packed;
    bool ready = false;
};

template<std::size_t Width>
void interleave(Bytes dst, View weights, View scales) {
    for (std::size_t i = 0; i < scales.size(); ++i) {
        auto* block = dst.data() + i * (Width + 1);
        *block = scales[i];
        std::memcpy(block + 1, weights.data() + i * Width, Width);
    }
}

// A slot is reserved in file order, owned exclusively by a worker, then
// published to the single writer. It cannot be reused until the write finishes.
class Pipeline {
    const Plan& plan_;
    std::vector<std::byte> pool_;
    std::vector<Slot> slots_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t next_ = 0, head_ = 0, used_ = 0, peak_ = 0;
    std::size_t entry_, end_;
    u64 first_ = 0;
    bool cancelled_ = false;
    std::exception_ptr failure_;
    std::vector<std::jthread> workers_; // Destroy and join before mutex and slots.

    Slot* claim() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return cancelled_ || entry_ == end_ || used_ < slots_.size(); });
        if (cancelled_ || entry_ == end_) return nullptr;
        const Entry& e = plan_.entries[entry_];
        Slot& slot = slots_[next_];
        next_ = (next_ + 1) % slots_.size();
        peak_ = std::max(peak_, ++used_);
        slot.entry = entry_;
        slot.first = first_;
        const auto capacity = slot.storage.size() / (2 * (e.width + 1));
        slot.blocks = std::min<u64>(capacity, e.blocks - first_);
        first_ += slot.blocks;
        if (first_ == e.blocks) {
            ++entry_;
            first_ = 0;
        }
        return &slot;
    }

    void worker() noexcept {
        try {
            Reader weights, scales;
            while (auto* slot = claim()) {
                const auto& e = plan_.entries[slot->entry];
                const auto& source = plan_.sources[e.source];
                // Capacity above accounts for both the input and the packed copy.
                auto w = slot->storage.first(slot->blocks * e.width);
                auto s = slot->storage.subspan(w.size(), slot->blocks);
                auto n = w.size() + s.size();
                auto packed = slot->storage.subspan(n, n);
                weights.read(plan_, source.weight_file, add(e.weight_offset, mul(slot->first, e.width)), w);
                scales.read(plan_, source.scale_file, add(e.scale_offset, slot->first), s);
                if (e.width == 16) interleave<16>(packed, w, s);
                else interleave<32>(packed, w, s);
                {
                    std::lock_guard lock(mutex_);
                    slot->packed = packed;
                    slot->ready = true;
                }
                changed_.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard lock(mutex_);
                if (!failure_) failure_ = std::current_exception();
                cancelled_ = true;
            }
            changed_.notify_all();
        }
    }

public:
    Pipeline(const Plan& plan, const Options& opts, std::size_t begin, std::size_t end)
        : plan_(plan), pool_(opts.buffer_bytes), slots_(2 * opts.num_threads),
          entry_(begin), end_(end) {
        auto size = pool_.size() / slots_.size();
        require(size >= 66, "buffer pool cannot hold one MXFP8 block per slot");
        for (std::size_t i = 0; i < slots_.size(); ++i)
            slots_[i].storage = Bytes(pool_).subspan(size * i, size);
    }

    ~Pipeline() {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
        }
        changed_.notify_all();
    }

    void start(unsigned threads) {
        workers_.reserve(threads);
        for (unsigned i = 0; i < threads; ++i) workers_.emplace_back([this] { worker(); });
    }

    const Slot& front() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return failure_ || slots_[head_].ready; });
        if (failure_) std::rethrow_exception(failure_);
        return slots_[head_];
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            slots_[head_].ready = false;
            head_ = (head_ + 1) % slots_.size();
            --used_;
        }
        changed_.notify_all();
    }
    std::size_t peak() {
        std::lock_guard lock(mutex_);
        return peak_;
    }
    std::size_t size() const { return pool_.size(); }
};

} // namespace

void stream_entries(const Plan& plan, const Options& options, Stats& stats,
                    std::ostream& output, std::ostream& journal, std::vector<u32>& crcs) {
    std::size_t begin = crcs.size(), end = plan.entries.size();
    if (options.stop_after) end = begin + std::min(end - begin, *options.stop_after);
    if (begin == end) return;

    Pipeline pipeline(plan, options, begin, end);
    stats.pool_bytes = pipeline.size();
    pipeline.start(options.num_threads);
    seek_write(output, add(plan.data_start, plan.entries[begin].offset));
    constexpr std::array<std::byte, sector> zeros{};
    while (crcs.size() < end) {
        const auto& e = plan.entries[crcs.size()];
        Crc crc;
        u64 remaining = e.blocks;
        while (remaining) {
            const auto& slot = pipeline.front();
            require(slot.entry == crcs.size() && slot.first == e.blocks - remaining,
                    "out-of-order pipeline chunk");
            write_all(output, slot.packed);
            crc.update(slot.packed);
            remaining -= slot.blocks;
            pipeline.release();
        }
        auto pad = aligned(e.size()) - e.size();
        if (pad) write_all(output, View(zeros).first(pad));
        flush(output);
        checkpoint(journal, crcs.size(), crc.value());
        crcs.push_back(crc.value());
        ++stats.written;
        stats.bytes_written = add(stats.bytes_written, e.size());
    }
    stats.peak_in_flight = pipeline.peak();
}

} // namespace mxpack::detail
