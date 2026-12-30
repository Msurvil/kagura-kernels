#include "trs/checkpoint.hpp"
#include "storage.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

namespace trs {
namespace {

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto remainder = i;
        for (int bit = 0; bit < 8; ++bit) {
            remainder = (remainder >> 1) ^ ((remainder & 1) ? 0x82f63b78u : 0u);
        }
        table[i] = remainder;
    }
    return table;
}();

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
constexpr std::uint32_t magic = 0x31535254u; // TRS1 in little-endian order
constexpr std::uint32_t record_size = 227;
using Record = std::array<std::byte, record_size>;

struct Writer {
    Record& bytes;
    std::size_t position = 0;

    template<class T>
    void operator()(T value) {
        if constexpr (std::is_same_v<T, double>) {
            (*this)(std::bit_cast<std::uint64_t>(value));
        } else {
            static_assert(std::is_unsigned_v<T> || std::is_enum_v<T>);
            constexpr auto width = std::is_same_v<T, bool> ? 1 : sizeof(T);
            auto bits = static_cast<std::uint64_t>(value);
            for (std::size_t i = 0; i < width; ++i) {
                bytes.at(position++) = static_cast<std::byte>(bits & 0xffu);
                bits >>= 8;
            }
        }
    }
};

struct Reader {
    const Record& bytes;
    std::size_t position = 0;
    bool canonical = true;

    template<class T>
    void operator()(T& value) {
        if constexpr (std::is_same_v<T, double>) {
            std::uint64_t bits{};
            (*this)(bits);
            value = std::bit_cast<double>(bits);
        } else {
            static_assert(std::is_unsigned_v<T> || std::is_enum_v<T>);
            constexpr auto width = std::is_same_v<T, bool> ? 1 : sizeof(T);
            std::uint64_t bits = 0;
            for (std::size_t i = 0; i < width; ++i) {
                bits |= std::to_integer<std::uint64_t>(bytes.at(position++)) << (8 * i);
            }
            if constexpr (std::is_same_v<T, bool>) {
                canonical = canonical && bits <= 1;
            }
            value = static_cast<T>(bits);
        }
    }
};

// The field order is shared by encoder and decoder. No object layout is persisted.
template<class Archive, class State>
void transfer(Archive& field, State& s) {
    field(s.step);
    field(s.epoch);
    field(s.tokens_seen);
    field(s.rng_state);
    auto& lr = s.lr_state.config;
    field(lr.kind);
    field(lr.warmup_steps);
    field(lr.total_steps);
    field(lr.lr_max);
    field(lr.lr_min);
    field(lr.stable_fraction);
    field(lr.tail);
    field(lr.exponential_rate);
    field(s.lr_state.step);
    field(s.ema_loss);
    auto& g = s.grad_stats;
    field(g.config.max_norm);
    field(g.config.epsilon);
    field(g.config.ema_decay);
    field(g.config.spike_factor);
    field(g.config.window);
    field(g.config.skip_spikes);
    field(g.ema_norm);
    field(g.accepted);
    field(g.clipped);
    field(g.spikes);
    field(g.skipped);
    for (auto& word : g.history) {
        field(word);
    }
    field(s.best_val_loss);
}

bool valid_state(const TrainingState& s) noexcept {
    return valid(s.lr_state.config) && valid(s.grad_stats) && std::isfinite(s.ema_loss) &&
           (std::isfinite(s.best_val_loss) ||
            s.best_val_loss == std::numeric_limits<double>::infinity());
}

std::uint32_t checksum(const Record& record) noexcept {
    return crc32c(std::span(record).first<record_size - 4>());
}

Record encode(const TrainingState& state) {
    if (!valid_state(state)) {
        throw std::invalid_argument("invalid training state");
    }
    Record record{};
    Writer write{record};
    write(magic);
    write(record_size);
    transfer(write, state);
    write(checksum(record));
    if (write.position != record_size) {
        throw std::logic_error("incorrect TRS1 record size");
    }
    return record;
}

enum class Status { Missing, Invalid, Valid };

Status read_record(const std::filesystem::path& path, Record& bytes, TrainingState& state) {
    switch (detail::read_file(path, bytes)) {
    case detail::ReadStatus::Missing: return Status::Missing;
    case detail::ReadStatus::WrongSize: return Status::Invalid;
    case detail::ReadStatus::Complete: break;
    }
    std::uint32_t tag{}, size{}, crc{};
    Reader read{bytes};
    read(tag);
    read(size);
    transfer(read, state);
    read(crc);
    if (tag != magic || size != record_size || crc != checksum(bytes) ||
        !read.canonical || !valid_state(state)) {
        return Status::Invalid;
    }
    return Status::Valid;
}

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    std::uint32_t remainder = 0xffffffffu;
    for (const auto byte : bytes) {
        const auto index = (remainder ^ std::to_integer<unsigned>(byte)) & 0xffu;
        remainder = (remainder >> 8) ^ crc_table[index];
    }
    return ~remainder;
}

CheckpointManager::CheckpointManager(std::filesystem::path path)
    : path_(std::move(path)), previous_(path_), temporary_(path_),
      previous_temporary_(path_), directory_(path_.parent_path()) {
    if (!path_.has_filename() || path_.filename() == "." || path_.filename() == "..") {
        throw std::invalid_argument("checkpoint requires a file name");
    }
    if (directory_.empty()) {
        directory_ = ".";
    }
    previous_ += ".prev";
    temporary_ += ".tmp";
    previous_temporary_ += ".prev.tmp";
}

void CheckpointManager::save(const TrainingState& state) const {
    const Record next = encode(state);
    Record original{};
    TrainingState prior{};
    if (read_record(path_, original, prior) == Status::Valid) {
        // Commit a verified backup first. A damaged primary must never
        // replace the last good backup, even during the next save.
        detail::publish(previous_temporary_, previous_, directory_, original);
    }
    detail::publish(temporary_, path_, directory_, next);
}

std::optional<RestoredCheckpoint> CheckpointManager::load() const {
    Record bytes{};
    TrainingState state{};
    Status primary;
    try {
        primary = read_record(path_, bytes, state);
    } catch (const std::system_error&) {
        if (read_record(previous_, bytes, state) == Status::Valid) {
            return RestoredCheckpoint{state, true};
        }
        throw;
    }
    if (primary == Status::Valid) {
        return RestoredCheckpoint{state, false};
    }
    const auto backup = read_record(previous_, bytes, state);
    if (backup == Status::Valid) {
        return RestoredCheckpoint{state, true};
    }
    if (primary == Status::Missing && backup == Status::Missing) {
        return std::nullopt;
    }
    throw std::runtime_error("no valid TRS1 checkpoint remains");
}

} // namespace trs
