#include "wal/wal.hpp"

#include "crc32c.hpp"
#include "file.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace wal {
namespace fs = std::filesystem;
namespace {
using detail::File;
using detail::crc32c;
using detail::sync_directory;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr std::string_view magic = "WAL1";
constexpr std::size_t header_size = 24;
constexpr std::size_t crc_offset = 20;
constexpr auto max_id = std::numeric_limits<u64>::max();

template<class T>
void put_le(char* p, T value) {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        p[i] = static_cast<char>(value & 255);
        value >>= 8;
    }
}

template<class T>
T get_le(const char* p) {
    T value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        value |= static_cast<T>(static_cast<unsigned char>(p[i])) << (8 * i);
    }
    return value;
}

void encode(std::string& frame, u64 lsn, u32 flags, std::string_view payload) {
    frame.resize(header_size);
    std::memcpy(frame.data(), magic.data(), magic.size());
    put_le(frame.data() + 4, static_cast<u32>(payload.size()));
    put_le(frame.data() + 8, lsn);
    put_le(frame.data() + 16, flags);
    const auto prefix = std::string_view(frame).substr(0, crc_offset);
    put_le(frame.data() + crc_offset, crc32c(payload, crc32c(prefix)));
    frame.append(payload);
}

struct Segment {
    fs::path path;
    u64 id;
    u64 bytes = 0;
    u64 first = 0;
    u64 last = 0;
};

[[noreturn]] void corrupt(const Segment& segment, u64 offset) {
    throw Error(ErrorCode::CorruptMidLog, "corrupt WAL segment " + std::to_string(segment.id) +
                                          " at byte " + std::to_string(offset));
}

std::string filename(u64 id) {
    const auto digits = std::to_string(id);
    return "wal_" + std::string(digits.size() < 6 ? 6 - digits.size() : 0, '0') + digits + ".log";
}

std::deque<Segment> discover(const fs::path& dir) {
    std::deque<Segment> segments;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (!name.starts_with("wal_") || !name.ends_with(".log")) {
            continue;
        }
        const auto* begin = name.data() + 4;
        const auto* end = name.data() + name.size() - 4;
        u64 id = 0;
        const auto result = std::from_chars(begin, end, id);
        if (result.ec != std::errc{} || result.ptr != end || id == 0 || name != filename(id) ||
            !fs::is_regular_file(entry.symlink_status())) {
            throw Error(ErrorCode::CorruptMidLog, "invalid WAL segment name or type");
        }
        segments.push_back({entry.path(), id, entry.file_size()});
    }
    std::sort(segments.begin(), segments.end(),
              [](const Segment& a, const Segment& b) { return a.id < b.id; });
    for (std::size_t i = 1; i < segments.size(); ++i) {
        if (segments[i].id != segments[i - 1].id + 1) {
            corrupt(segments[i], 0);
        }
    }
    return segments;
}

// Bounded reads also let a replay stop at the captured end of an active file.
// Recovery never allocates a payload buffer based on an unverified length.
class Reader {
    File file_;
    const u64 limit_;
    u64 pos_ = 0;
    std::array<char, 64 * 1024> block_;
    std::size_t used_ = 0;
    std::size_t available_ = 0;

    std::string_view chunk(std::size_t requested) {
        if (used_ == available_) {
            const auto size = std::min<u64>(block_.size(), remaining());
            available_ = file_.read(block_.data(), static_cast<std::size_t>(size));
            used_ = 0;
            if (available_ == 0) {
                throw Error(ErrorCode::Io, "unexpected EOF while reading WAL");
            }
        }
        const auto count = std::min(requested, available_ - used_);
        const std::string_view bytes(block_.data() + used_, count);
        pos_ += count;
        used_ += count;
        return bytes;
    }

    template<std::size_t N>
    void read_bytes(std::array<char, N>& dst) {
        for (std::size_t n = 0; n < N;) {
            const auto part = chunk(N - n);
            std::memcpy(dst.data() + n, part.data(), part.size());
            n += part.size();
        }
    }

    void seek(u64 offset) {
        const auto start = pos_ - used_;
        if (offset >= start && offset <= start + available_) {
            used_ = static_cast<std::size_t>(offset - start);
        } else {
            file_.seek(offset);
            used_ = available_ = 0;
        }
        pos_ = offset;
    }

public:
    explicit Reader(const Segment& segment)
        : file_(segment.path, File::Mode::Read), limit_(segment.bytes) {}

    u64 position() const { return pos_; }
    u64 remaining() const { return limit_ - pos_; }

    bool decode(Record& out, bool copy_payload) {
        if (remaining() < header_size) {
            return false;
        }
        std::array<char, header_size> header;
        read_bytes(header);
        const char* p = header.data();
        std::size_t left = get_le<u32>(p + 4);
        if (std::string_view(p, magic.size()) != magic || left > remaining()) {
            return false;
        }
        out.lsn = get_le<u64>(p + 8);
        out.flags = get_le<u32>(p + 16);
        out.payload.clear();
        auto crc = crc32c({p, crc_offset});
        while (left != 0) {
            const auto bytes = chunk(left);
            crc = crc32c(bytes, crc);
            if (copy_payload) {
                out.payload.append(bytes);
            }
            left -= bytes.size();
        }
        return crc == get_le<u32>(p + crc_offset);
    }

    // A corrupt length can consume later frames or point beyond EOF. Search
    // independently of the failed frame's length before authorizing a repair.
    bool has_successor(u64 bad_offset, u64 last_good_lsn) {
        seek(bad_offset + 1);
        Record candidate{};
        std::array<char, 16> prefix;
        while (remaining() >= prefix.size()) {
            const auto start = pos_;
            const auto bytes = chunk(block_.size());
            const auto index = bytes.find(magic.front());
            if (index == std::string_view::npos) {
                continue;
            }
            const auto offset = start + index;
            seek(offset);
            if (remaining() < prefix.size()) {
                break;
            }
            read_bytes(prefix);
            if (std::string_view(prefix.data(), magic.size()) == magic) {
                // The next write might itself be torn. Its expected LSN
                // provides evidence of middle damage even without a full CRC.
                if (last_good_lsn <= max_id - 2 && get_le<u64>(prefix.data() + 8) == last_good_lsn + 2) {
                    return true;
                }
                seek(offset);
                if (decode(candidate, false)) {
                    return true;
                }
            }
            seek(offset + 1);
        }
        return false;
    }
};

fs::path prepare_directory(const fs::path& path) {
    const auto dir = fs::absolute(path);
    std::vector<fs::path> parents;
    for (auto p = dir; !fs::exists(p); p = p.parent_path()) {
        if (p == p.parent_path()) {
            throw Error(ErrorCode::Io, "missing filesystem root");
        }
        parents.push_back(p.parent_path());
    }
    fs::create_directories(dir);
    for (const auto& parent : parents) {
        sync_directory(parent);
    }
    return dir;
}

}  // namespace

struct Wal::Impl {
    fs::path dir;
    Options options;
    File lock;
    std::deque<Segment> segments;
    std::optional<File> writer;
    std::string frame;
    u64 last = 0;
    u64 discarded = 0;
    bool failed = false;

    Impl(const fs::path& path, Options opts)
        : dir(prepare_directory(path)), options(opts),
          lock(dir / ".wal.lock", File::Mode::Lock), segments(discover(dir)) {
        if (segments.empty()) {
            create_segment(1);
        } else {
            recover();
        }
    }

    void check_open() const {
        if (failed) {
            throw Error(ErrorCode::Io, "reopen WAL after failed mutation");
        }
    }

    void create_segment(u64 id) {
        segments.push_back({dir / filename(id), id});
        writer.emplace(segments.back().path, File::Mode::Create);
        writer->sync();
        sync_directory(dir);
    }

    void recover() {
        Record record{};
        for (auto& segment : segments) {
            const bool active = &segment == &segments.back();
            Reader input(segment);
            while (input.remaining()) {
                const auto offset = input.position();
                if (!input.decode(record, false)) {
                    if (!active || input.has_successor(offset, last)) {
                        corrupt(segment, offset);
                    }
                    discarded = segment.bytes - offset;
                    segment.bytes = offset;
                    break;
                }
                // After prefix deletion the first retained LSN is the new base.
                if (record.lsn == 0 || ((last != 0 || segment.id == 1) && record.lsn != last + 1)) {
                    corrupt(segment, offset);
                }
                if (segment.first == 0) {
                    segment.first = record.lsn;
                }
                last = segment.last = record.lsn;
            }
            if (segment.first == 0 && (!active || (last == 0 && segment.id != 1))) {
                corrupt(segment, 0);
            }
        }
        auto& tail = segments.back();
        writer.emplace(tail.path, File::Mode::Update);
        if (discarded) {
            writer->truncate(tail.bytes);
            writer->sync();
        } else {
            writer->seek(tail.bytes);
        }
        sync_directory(dir);
    }
};

Wal::Wal(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wal::~Wal() = default;
Wal::Wal(Wal&&) noexcept = default;
Wal& Wal::operator=(Wal&&) noexcept = default;

Wal Wal::open_and_recover(const fs::path& dir, Options options) {
    if (dir.empty() || options.max_segment_bytes < header_size ||
        options.max_segment_bytes > static_cast<u64>(std::numeric_limits<std::int64_t>::max())) {
        throw Error(ErrorCode::InvalidArgument, "invalid WAL directory or segment size");
    }
    try {
        return Wal(std::make_unique<Impl>(dir, options));
    } catch (const fs::filesystem_error& error) {
        throw Error(ErrorCode::Io, error.what());
    }
}

u64 Wal::last_lsn() const noexcept { return impl_->last; }
u64 Wal::discarded_tail_bytes() const noexcept { return impl_->discarded; }

u64 Wal::append(std::string_view payload, u32 flags) {
    auto& state = *impl_;
    state.check_open();
    const auto limit = state.options.max_segment_bytes;
    if (payload.size() > std::numeric_limits<u32>::max() ||
        payload.size() > limit - header_size || payload.size() > state.frame.max_size() - header_size) {
        throw Error(ErrorCode::RecordTooLarge, "record exceeds segment or framing limit");
    }
    const auto& current = state.segments.back();
    const bool rotate = current.bytes > limit - header_size - payload.size();
    if (state.last == max_id || (rotate && current.id == max_id)) {
        throw Error(ErrorCode::Exhausted, "WAL sequence exhausted");
    }
    const u64 lsn = state.last + 1;
    encode(state.frame, lsn, flags, payload);
    try {
        if (rotate) {
            state.writer->sync();
            state.create_segment(current.id + 1);
        }
        state.writer->write_all(state.frame);
    } catch (...) {
        state.failed = true;
        throw;
    }
    auto& tail = state.segments.back();
    tail.bytes += state.frame.size();
    if (tail.first == 0) {
        tail.first = lsn;
    }
    tail.last = state.last = lsn;
    return lsn;
}

void Wal::sync() {
    impl_->check_open();
    try {
        impl_->writer->sync();
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

std::size_t Wal::truncate_before(u64 checkpoint_lsn) {
    auto& state = *impl_;
    state.check_open();
    std::size_t count = 0;
    // The newest nonempty segment anchors the LSN even after a crash that
    // left the next segment empty. Persist that anchor before unlinking.
    while (state.segments.front().last < checkpoint_lsn &&
           state.segments.front().last < state.last) {
        if (count == 0) {
            sync();
        }
        try {
            std::error_code ec;
            if (!fs::remove(state.segments.front().path, ec)) {
                throw Error(ErrorCode::Io, "cannot remove WAL segment: " + ec.message());
            }
            sync_directory(state.dir);  // A crash can only remove a contiguous prefix.
        } catch (...) {
            state.failed = true;
            throw;
        }
        state.segments.pop_front();
        ++count;
    }
    return count;
}

struct RecordRange::Snapshot {
    std::vector<Segment> segments;
    u64 from;
};

struct RecordRange::iterator::Cursor {
    std::shared_ptr<const Snapshot> snapshot;
    std::size_t index = 0;
    std::optional<Reader> input;
    Record record{};

    explicit Cursor(std::shared_ptr<const Snapshot> plan) : snapshot(std::move(plan)) {
        advance();
    }

    void advance() {
        while (index < snapshot->segments.size()) {
            const auto& segment = snapshot->segments[index];
            if (!input) {
                input.emplace(segment);
            }
            const auto offset = input->position();
            const u64 expected = offset == 0 ? segment.first : record.lsn + 1;
            if (!input->decode(record, expected >= snapshot->from) || record.lsn != expected ||
                (input->remaining() == 0) != (record.lsn == segment.last)) {
                corrupt(segment, offset);
            }
            if (input->remaining() == 0) {
                input.reset();
                ++index;
            }
            if (record.lsn >= snapshot->from) {
                return;
            }
        }
        snapshot.reset();
    }
};

RecordRange::RecordRange(std::shared_ptr<const Snapshot> snapshot)
    : snapshot_(std::move(snapshot)) {}

RecordRange::iterator RecordRange::begin() const { return iterator(snapshot_); }

RecordRange::iterator::iterator(std::shared_ptr<const Snapshot> snapshot)
    : cursor_(std::make_shared<Cursor>(std::move(snapshot))) {}

const Record& RecordRange::iterator::operator*() const { return cursor_->record; }

RecordRange::iterator& RecordRange::iterator::operator++() {
    cursor_->advance();
    return *this;
}

bool RecordRange::iterator::operator==(std::default_sentinel_t) const noexcept {
    return !cursor_ || !cursor_->snapshot;
}

RecordRange Wal::records(u64 from_lsn) const {
    impl_->check_open();
    auto plan = std::make_shared<RecordRange::Snapshot>();
    plan->from = from_lsn;
    for (const auto& segment : impl_->segments) {
        if (segment.last != 0 && segment.last >= from_lsn) {
            plan->segments.push_back(segment);
        }
    }
    return RecordRange(std::move(plan));
}

}  // namespace wal
