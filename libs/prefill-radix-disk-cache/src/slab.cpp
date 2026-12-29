#include "slab.hpp"

#include <array>
#include <bit>

namespace prefill {
namespace {

constexpr auto checksum_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto bits = i;
        for (unsigned k = 0; k < 8; ++k)
            bits = (bits >> 1) ^ ((bits & 1u) ? 0x82F63B78u : 0u);
        table[i] = bits;
    }
    return table;
}

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    static constexpr auto table = checksum_table();
    std::uint32_t crc = 0xFFFFFFFFu;
    for (auto b : bytes)
        crc = table[(crc ^ std::bit_cast<std::uint8_t>(b)) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

namespace detail {

Slab::Slab(const CacheConfig& config) : width_(config.page_bytes), limit_(config.disk_budget) {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    if (width_ == 0 || limit_ >= busy || config.ram_budget > max_size - limit_ ||
        config.ram_budget + limit_ > max_size / width_ ||
        limit_ > std::numeric_limits<std::streamoff>::max() / width_ ||
        limit_ > std::numeric_limits<std::streamsize>::max() / width_)
        throw std::invalid_argument("invalid page size or cache capacity");
    if (limit_ == 0) return;
    if (config.slab_path.empty()) throw std::invalid_argument("missing slab path");
    file_.open(config.slab_path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!file_) throw std::ios_base::failure("cannot create cache slab");
}

std::vector<Slot> Slab::store(std::span<const std::byte> pages) {
    const auto count = pages.size() / width_;
    std::vector<Slot> ids;
    ids.reserve(count);
    try {
        for (std::size_t i = 0; i < count; ++i) {
            Slot id = free_;
            if (id == end) {
                if (slots_.size() == limit_) throw std::logic_error("disk budget exhausted");
                id = slots_.size();
                slots_.emplace_back();
            } else {
                free_ = slots_[id].next;
            }
            ids.push_back(id);
            slots_[id] = {busy, crc32c(pages.subspan(i * width_, width_))};
        }

        file_.clear();
        for (std::size_t i = 0; i < count;) {
            auto next = i + 1;
            while (next < count && ids[next] == ids[next - 1] + 1) ++next;
            file_.seekp(static_cast<std::streamoff>(offset(ids[i])));
            file_.write(reinterpret_cast<const char*>(pages.data() + i * width_),
                        static_cast<std::streamsize>((next - i) * width_));
            if (!file_) throw std::ios_base::failure("cache slab write failed");
            i = next;
        }
        file_.flush();
        if (!file_) throw std::ios_base::failure("cache slab flush failed");
    } catch (...) {
        release(ids);
        throw;
    }
    return ids;
}

void Slab::release(std::span<const Slot> slots) noexcept {
    // Reverse order preserves consecutive extents when a run is reused.
    for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
        slots_[*it].next = free_;
        free_ = *it;
    }
}

void Slab::read(DiskExtent extent, std::span<std::byte> output) {
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(extent.file_offset));
    file_.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(extent.byte_len));
    if (!file_) throw CorruptionError("short or unreadable cache slab extent");
    auto id = static_cast<Slot>(extent.file_offset / width_);
    for (std::size_t pos = 0; pos < extent.byte_len; pos += width_, ++id) {
        if (crc32c(output.subspan(pos, width_)) != slots_[id].crc)
            throw CorruptionError("cache slab CRC32C mismatch");
    }
}

bool Slab::valid(std::size_t live) const noexcept {
    if (live > slots_.size() || slots_.size() > limit_) return false;
    auto count = live;
    for (auto id = free_; id != end; id = slots_[id].next) {
        if (id >= slots_.size() || ++count > slots_.size()) return false;
    }
    return count == slots_.size();
}

} // namespace detail
} // namespace prefill
