#include "draft_tap_ring/tap_ring.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace draft_tap {
namespace {

constexpr std::uint32_t crc32c_step(std::uint32_t value) noexcept {
    for (int bit = 0; bit < 8; ++bit) {
        value = (value >> 1U) ^ ((value & 1U) != 0U ? 0x82F63B78U : 0U);
    }
    return value;
}

constexpr std::array<std::uint32_t, 256> make_crc_table() noexcept {
    std::array<std::uint32_t, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = crc32c_step(static_cast<std::uint32_t>(i));
    }
    return table;
}

constexpr auto crc_table = make_crc_table();

std::size_t checked_frame_width(std::size_t num_taps, std::size_t hidden_dim) {
    if (num_taps == 0 || hidden_dim == 0) {
        throw std::invalid_argument("num_taps and hidden_dim must be non-zero");
    }
    if (num_taps > std::numeric_limits<std::size_t>::max() / hidden_dim) {
        throw std::length_error("tap frame width overflows size_t");
    }
    return num_taps * hidden_dim;
}

std::size_t checked_storage_size(std::size_t capacity, std::size_t frame_width) {
    if (capacity == 0) {
        throw std::invalid_argument("capacity must be non-zero");
    }
    if (capacity > std::numeric_limits<std::size_t>::max() / 2U ||
        capacity * 2U > std::numeric_limits<std::size_t>::max() / frame_width) {
        throw std::length_error("tap ring storage size overflows size_t");
    }
    return capacity * 2U * frame_width;
}

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const std::byte byte : bytes) {
        const auto value = std::to_integer<std::uint8_t>(byte);
        crc = crc_table[(crc ^ value) & 0xFFU] ^ (crc >> 8U);
    }
    return crc ^ 0xFFFFFFFFU;
}

std::uint32_t crc32c(std::span<const quantized_word> words) noexcept {
    return crc32c(std::as_bytes(words));
}

TapRing::TapRing(std::size_t capacity, std::size_t num_taps, std::size_t hidden_dim)
    : capacity_(capacity),
      num_taps_(num_taps),
      hidden_dim_(hidden_dim),
      frame_width_(checked_frame_width(num_taps, hidden_dim)),
      storage_(checked_storage_size(capacity, frame_width_)) {}

void TapRing::push(std::span<const quantized_word> frame) {
    if (frame.size() != frame_width_) {
        throw std::invalid_argument("tap frame has an unexpected width");
    }
    const std::size_t offset = next_slot_ * frame_width_;
    const std::size_t mirror_offset = (next_slot_ + capacity_) * frame_width_;
    std::copy(frame.begin(), frame.end(), storage_.begin() + static_cast<std::ptrdiff_t>(offset));
    std::copy(frame.begin(), frame.end(), storage_.begin() + static_cast<std::ptrdiff_t>(mirror_offset));
    next_slot_ = (next_slot_ + 1U) % capacity_;
    if (size_ < capacity_) {
        ++size_;
    }
}

void TapRing::rewind(std::size_t rejected_count) {
    if (rejected_count > size_) {
        throw std::out_of_range("cannot rewind more frames than the ring contains");
    }
    next_slot_ = (next_slot_ + capacity_ - (rejected_count % capacity_)) % capacity_;
    size_ -= rejected_count;
}

void TapRing::clear() noexcept {
    next_slot_ = 0;
    size_ = 0;
}

std::span<const quantized_word> TapRing::latest(std::size_t count) const {
    if (count > size_) {
        throw std::out_of_range("requested more frames than the ring contains");
    }
    if (count == 0) {
        return {};
    }
    const std::size_t start = (next_slot_ + capacity_ - count) % capacity_;
    // The second half mirrors the first half, so a wrapped logical sequence
    // beginning at start is contiguous in [start, start + count).
    const std::size_t offset = start * frame_width_;
    return std::span<const quantized_word>(storage_.data() + offset, count * frame_width_);
}

std::span<const quantized_word> TapRing::frame_at(std::size_t oldest_index) const {
    if (oldest_index >= size_) {
        throw std::out_of_range("frame index is outside the ring");
    }
    const std::size_t oldest_slot = (next_slot_ + capacity_ - size_) % capacity_;
    const std::size_t slot = (oldest_slot + oldest_index) % capacity_;
    return std::span<const quantized_word>(storage_.data() + slot * frame_width_, frame_width_);
}

class TapRingCheckpoint::Impl {
public:
    using Word = quantized_word;
    static constexpr std::uint32_t invalid_block = std::numeric_limits<std::uint32_t>::max();

    struct PendingFrame {
        std::vector<Word> data;
        std::uint32_t block = invalid_block;
    };
    struct FrameRef {
        bool pending = false;
        std::uint32_t value = invalid_block;
    };
    struct PendingOp {
        enum class Kind : std::uint8_t { append, rewind };
        Kind kind;
        std::uint32_t value = 0;
    };
    struct Block {
        bool active = false;
        std::uint32_t crc = 0;
        std::vector<Word> data;
    };
    struct StoredOp {
        enum class Kind : std::uint8_t { append, rewind };
        Kind kind;
        std::uint32_t block = invalid_block;
        std::uint32_t count = 0;
    };
    struct Checkpoint {
        std::uint64_t turn = 0;
        std::optional<std::uint64_t> parent;
        std::vector<StoredOp> delta;
        std::vector<std::uint32_t> state;
        std::size_t bytes = 0;
    };

    TapRing ring;
    std::size_t budget;
    std::deque<FrameRef> state;
    std::vector<PendingFrame> pending_frames;
    std::vector<PendingOp> pending_ops;
    std::vector<Block> blocks;
    std::vector<std::uint32_t> free_blocks;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> crc_index;
    std::unordered_map<std::uint64_t, Checkpoint> checkpoints;
    std::list<std::uint64_t> lru;
    std::optional<std::uint64_t> active_turn;

    Impl(std::size_t capacity, std::size_t num_taps, std::size_t hidden_dim, std::size_t byte_budget)
        : ring(capacity, num_taps, hidden_dim), budget(byte_budget) {
        if (budget == 0) {
            throw std::invalid_argument("checkpoint byte budget must be non-zero");
        }
        pending_frames.reserve(capacity);
        pending_ops.reserve(capacity * 2U);
        blocks.reserve(std::max<std::size_t>(capacity, 16U));
        checkpoints.reserve(16U);
    }

    std::uint32_t find_or_create_block(std::span<const Word> data, std::uint32_t known_crc = 0) {
        const std::uint32_t crc = known_crc == 0 ? crc32c(data) : known_crc;
        auto found = crc_index.find(crc);
        if (found != crc_index.end()) {
            for (const std::uint32_t id : found->second) {
                if (id < blocks.size() && blocks[id].active && blocks[id].data.size() == data.size() &&
                    std::equal(blocks[id].data.begin(), blocks[id].data.end(), data.begin())) {
                    return id;
                }
            }
        }

        std::uint32_t id;
        if (free_blocks.empty()) {
            if (blocks.size() >= static_cast<std::size_t>(invalid_block)) {
                throw std::length_error("too many checkpoint blocks");
            }
            id = static_cast<std::uint32_t>(blocks.size());
            blocks.emplace_back();
        } else {
            id = free_blocks.back();
            free_blocks.pop_back();
        }
        Block& block = blocks[id];
        block.active = true;
        block.crc = crc;
        block.data.assign(data.begin(), data.end());
        crc_index[crc].push_back(id);
        return id;
    }

    std::uint32_t resolve_pending(std::uint32_t pending_id) {
        if (pending_id >= pending_frames.size()) {
            throw std::logic_error("invalid pending frame reference");
        }
        PendingFrame& frame = pending_frames[pending_id];
        if (frame.block == invalid_block) {
            frame.block = find_or_create_block(frame.data);
        }
        return frame.block;
    }

    std::size_t block_bytes() const noexcept {
        std::size_t total = 0;
        for (const Block& block : blocks) {
            if (block.active) {
                total += block.data.size() * sizeof(Word);
            }
        }
        return total;
    }

    std::size_t total_bytes() const noexcept {
        std::size_t total = block_bytes();
        for (const auto& entry : checkpoints) {
            total += entry.second.bytes;
        }
        return total;
    }

    void touch(std::uint64_t turn) {
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (*it == turn) {
                lru.erase(it);
                break;
            }
        }
        lru.push_back(turn);
    }

    void mark_checkpoint_blocks(const Checkpoint& checkpoint, std::vector<bool>& marked) const {
        for (const std::uint32_t id : checkpoint.state) {
            if (id < marked.size()) marked[id] = true;
        }
        for (const StoredOp& op : checkpoint.delta) {
            if (op.kind == StoredOp::Kind::append && op.block < marked.size()) marked[op.block] = true;
        }
    }

    void prune_blocks() {
        std::vector<bool> marked(blocks.size(), false);
        for (const auto& entry : checkpoints) {
            mark_checkpoint_blocks(entry.second, marked);
        }
        for (const FrameRef& ref : state) {
            if (!ref.pending && ref.value < marked.size()) marked[ref.value] = true;
        }
        for (std::uint32_t id = 0; id < blocks.size(); ++id) {
            if (blocks[id].active && !marked[id]) {
                const std::uint32_t crc = blocks[id].crc;
                auto found = crc_index.find(crc);
                if (found != crc_index.end()) {
                    auto& ids = found->second;
                    ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
                    if (ids.empty()) crc_index.erase(found);
                }
                blocks[id].data.clear();
                blocks[id].data.shrink_to_fit();
                blocks[id].active = false;
                free_blocks.push_back(id);
            }
        }
        for (PendingFrame& frame : pending_frames) {
            if (frame.block != invalid_block &&
                (frame.block >= marked.size() || !marked[frame.block])) {
                frame.block = invalid_block;
            }
        }
    }

    bool evict_to_budget(std::optional<std::uint64_t> protected_turn = std::nullopt) {
        while (total_bytes() > budget && !lru.empty()) {
            const std::uint64_t victim = lru.front();
            lru.pop_front();
            if (protected_turn.has_value() && victim == *protected_turn) {
                lru.push_back(victim);
                if (lru.size() == 1U) break;
                continue;
            }
            checkpoints.erase(victim);
            prune_blocks();
        }
        return total_bytes() <= budget;
    }

    void restore_state(const Checkpoint& checkpoint) {
        ring.clear();
        for (const std::uint32_t id : checkpoint.state) {
            if (id >= blocks.size() || !blocks[id].active) {
                throw std::runtime_error("checkpoint frame block was evicted");
            }
            ring.push(blocks[id].data);
        }
        state.clear();
        for (const std::uint32_t id : checkpoint.state) {
            state.push_back(FrameRef{false, id});
        }
        pending_frames.clear();
        pending_ops.clear();
    }
};

TapRingCheckpoint::TapRingCheckpoint(std::size_t capacity,
                                     std::size_t num_taps,
                                     std::size_t hidden_dim,
                                     std::size_t checkpoint_byte_budget)
    : impl_(std::make_unique<Impl>(capacity, num_taps, hidden_dim, checkpoint_byte_budget)) {}

TapRingCheckpoint::TapRingCheckpoint(TapRingCheckpoint&&) noexcept = default;
TapRingCheckpoint& TapRingCheckpoint::operator=(TapRingCheckpoint&&) noexcept = default;
TapRingCheckpoint::~TapRingCheckpoint() = default;

std::size_t TapRingCheckpoint::capacity() const noexcept { return impl_->ring.capacity(); }
std::size_t TapRingCheckpoint::num_taps() const noexcept { return impl_->ring.num_taps(); }
std::size_t TapRingCheckpoint::hidden_dim() const noexcept { return impl_->ring.hidden_dim(); }
std::size_t TapRingCheckpoint::frame_width() const noexcept { return impl_->ring.frame_width(); }
std::size_t TapRingCheckpoint::size() const noexcept { return impl_->ring.size(); }
bool TapRingCheckpoint::empty() const noexcept { return impl_->ring.empty(); }
bool TapRingCheckpoint::full() const noexcept { return impl_->ring.full(); }
std::size_t TapRingCheckpoint::checkpoint_byte_budget() const noexcept { return impl_->budget; }
std::size_t TapRingCheckpoint::checkpoint_bytes() const noexcept { return impl_->total_bytes(); }
std::size_t TapRingCheckpoint::checkpoint_count() const noexcept { return impl_->checkpoints.size(); }

void TapRingCheckpoint::push(std::span<const quantized_word> frame) {
    impl_->ring.push(frame);
    if (impl_->state.size() == impl_->ring.capacity()) {
        impl_->state.pop_front();
    }
    Impl::PendingFrame pending;
    pending.data.assign(frame.begin(), frame.end());
    const auto pending_id = static_cast<std::uint32_t>(impl_->pending_frames.size());
    impl_->pending_frames.push_back(std::move(pending));
    impl_->state.push_back(Impl::FrameRef{true, pending_id});
    impl_->pending_ops.push_back(Impl::PendingOp{Impl::PendingOp::Kind::append, pending_id});
}

void TapRingCheckpoint::rewind(std::size_t rejected_count) {
    impl_->ring.rewind(rejected_count);
    for (std::size_t i = 0; i < rejected_count; ++i) {
        impl_->state.pop_back();
    }
    impl_->pending_ops.push_back(Impl::PendingOp{
        Impl::PendingOp::Kind::rewind,
        static_cast<std::uint32_t>(rejected_count)});
}

void TapRingCheckpoint::clear() {
    impl_->ring.clear();
    impl_->state.clear();
    impl_->pending_frames.clear();
    impl_->pending_ops.clear();
    impl_->pending_ops.push_back(Impl::PendingOp{Impl::PendingOp::Kind::rewind, 0});
}

std::span<const quantized_word> TapRingCheckpoint::latest(std::size_t count) const {
    return impl_->ring.latest(count);
}

void TapRingCheckpoint::create_checkpoint(std::uint64_t turn_id) {
    if (impl_->checkpoints.find(turn_id) != impl_->checkpoints.end()) {
        throw std::invalid_argument("checkpoint turn already exists");
    }

    const std::optional<std::uint64_t> previous_active = impl_->active_turn;
    Impl::Checkpoint candidate;
    candidate.turn = turn_id;
    candidate.parent = impl_->active_turn;
    candidate.delta.reserve(impl_->pending_ops.size());
    for (const Impl::PendingOp& pending : impl_->pending_ops) {
        if (pending.kind == Impl::PendingOp::Kind::append) {
            candidate.delta.push_back(Impl::StoredOp{
                Impl::StoredOp::Kind::append,
                impl_->resolve_pending(pending.value),
                1});
        } else {
            candidate.delta.push_back(Impl::StoredOp{
                Impl::StoredOp::Kind::rewind,
                Impl::invalid_block,
                pending.value});
        }
    }
    candidate.state.reserve(impl_->state.size());
    for (const Impl::FrameRef& ref : impl_->state) {
        candidate.state.push_back(ref.pending ? impl_->resolve_pending(ref.value) : ref.value);
    }
    candidate.bytes = sizeof(Impl::Checkpoint) + candidate.delta.size() * sizeof(Impl::StoredOp) +
                      candidate.state.size() * sizeof(std::uint32_t);

    if (candidate.bytes > impl_->budget) {
        impl_->prune_blocks();
        throw std::length_error("checkpoint exceeds the byte budget");
    }
    impl_->checkpoints.emplace(turn_id, std::move(candidate));
    impl_->touch(turn_id);
    impl_->prune_blocks();
    if (!impl_->evict_to_budget(turn_id)) {
        impl_->lru.remove(turn_id);
        impl_->checkpoints.erase(turn_id);
        if (previous_active.has_value() &&
            impl_->checkpoints.find(*previous_active) != impl_->checkpoints.end()) {
            impl_->active_turn = previous_active;
        } else {
            impl_->active_turn.reset();
        }
        impl_->prune_blocks();
        throw std::length_error("checkpoint store byte budget cannot retain the checkpoint");
    }
    impl_->active_turn = turn_id;
    for (Impl::FrameRef& ref : impl_->state) {
        if (ref.pending) {
            ref = Impl::FrameRef{false, impl_->resolve_pending(ref.value)};
        }
    }
    impl_->pending_frames.clear();
    impl_->pending_ops.clear();
    impl_->prune_blocks();
}

void TapRingCheckpoint::restore_checkpoint(std::uint64_t turn_id) {
    auto found = impl_->checkpoints.find(turn_id);
    if (found == impl_->checkpoints.end()) {
        throw std::out_of_range("checkpoint was evicted or does not exist");
    }
    impl_->restore_state(found->second);
    impl_->active_turn = turn_id;
    impl_->touch(turn_id);
}

bool TapRingCheckpoint::has_checkpoint(std::uint64_t turn_id) const noexcept {
    return impl_->checkpoints.find(turn_id) != impl_->checkpoints.end();
}

std::size_t TapRingCheckpoint::checkpoint_delta_frames(std::uint64_t turn_id) const {
    const auto found = impl_->checkpoints.find(turn_id);
    if (found == impl_->checkpoints.end()) throw std::out_of_range("checkpoint does not exist");
    std::size_t count = 0;
    for (const Impl::StoredOp& op : found->second.delta) {
        if (op.kind == Impl::StoredOp::Kind::append) ++count;
    }
    return count;
}

std::size_t TapRingCheckpoint::checkpoint_delta_bytes(std::uint64_t turn_id) const {
    const auto found = impl_->checkpoints.find(turn_id);
    if (found == impl_->checkpoints.end()) throw std::out_of_range("checkpoint does not exist");
    std::size_t bytes = 0;
    std::vector<std::uint32_t> unique_blocks;
    for (const Impl::StoredOp& op : found->second.delta) {
        if (op.kind == Impl::StoredOp::Kind::append && op.block < impl_->blocks.size() &&
            impl_->blocks[op.block].active) {
            if (std::find(unique_blocks.begin(), unique_blocks.end(), op.block) == unique_blocks.end()) {
                unique_blocks.push_back(op.block);
                bytes += impl_->blocks[op.block].data.size() * sizeof(quantized_word);
            }
        }
    }
    return bytes;
}

std::uint32_t TapRingCheckpoint::checkpoint_frame_crc32c(std::uint64_t turn_id,
                                                         std::size_t delta_index) const {
    const auto found = impl_->checkpoints.find(turn_id);
    if (found == impl_->checkpoints.end()) throw std::out_of_range("checkpoint does not exist");
    std::size_t index = 0;
    for (const Impl::StoredOp& op : found->second.delta) {
        if (op.kind != Impl::StoredOp::Kind::append) continue;
        if (index++ == delta_index) {
            if (op.block >= impl_->blocks.size() || !impl_->blocks[op.block].active) {
                throw std::runtime_error("checkpoint frame block was evicted");
            }
            return impl_->blocks[op.block].crc;
        }
    }
    throw std::out_of_range("checkpoint delta frame index is outside the checkpoint");
}

} // namespace draft_tap
