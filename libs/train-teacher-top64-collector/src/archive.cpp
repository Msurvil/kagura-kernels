#include "codec.hpp"

#include <algorithm>
#include <fstream>
#include <vector>

namespace tk64 {
namespace {

using namespace detail;

constexpr std::size_t capacity = 64;
constexpr std::size_t table_size = 2 * (capacity + 1);
constexpr std::size_t header_size = 16;
constexpr std::size_t footer_size = 24;
constexpr std::uint32_t magic = 0x34364b54; // TK64
constexpr std::uint32_t end_magic = 0x31444e45; // END1
constexpr std::uint16_t version = 1;
static_assert(capacity * max_record <= UINT16_MAX);

void check_crc(Bytes bytes) {
    if (bytes.size() < 4 || crc32c(bytes.first(bytes.size() - 4)) !=
        load<std::uint32_t>(bytes.data() + bytes.size() - 4))
        throw ArchiveError("TK64 CRC32C mismatch");
}

} // namespace

struct Top64Writer::Impl {
    std::ofstream owned;
    std::ostream& stream;
    std::array<Byte, table_size + capacity * max_record + 4> chunk{};
    std::array<std::uint16_t, capacity + 1> offsets{};
    std::vector<Byte> directory;
    std::uint64_t position{};
    std::size_t count{}, pending{};
    bool finished{}, failed{};

    explicit Impl(const std::filesystem::path& path)
        : owned(path, std::ios::binary | std::ios::trunc), stream(owned) {
        header();
    }

    explicit Impl(std::ostream& output) : stream(output) { header(); }

    void write(Bytes bytes) {
        if (bytes.size() > UINT64_MAX - position) throw ArchiveError("archive too large");
        position += bytes.size();
        while (!bytes.empty()) {
            const auto n = std::min<std::size_t>(bytes.size(), 1u << 28);
            stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(n));
            if (!stream) throw ArchiveError("archive write failed");
            bytes = bytes.subspan(n);
        }
    }

    void header() {
        std::array<Byte, header_size> bytes{};
        store(bytes.data(), magic);
        store(bytes.data() + 4, version);
        store<std::uint16_t>(bytes.data() + 6, k);
        store<std::uint32_t>(bytes.data() + 8, capacity);
        store(bytes.data() + 12, crc32c(Bytes(bytes).first(12)));
        write(bytes);
    }

    void flush_chunk() {
        if (!pending) return;
        const auto next = directory.size();
        directory.resize(next + 8);
        store(directory.data() + next, position);

        // Place a variable-length offset table just before the payload.
        const auto table = 2 * (pending + 1);
        auto* start = chunk.data() + table_size - table;
        for (std::size_t i = 0; i <= pending; ++i) store(start + 2 * i, offsets[i]);
        const auto n = table + offsets[pending];
        store(start + n, crc32c({start, n}));
        write({start, n + 4});
        pending = 0;
    }

    void append(const Top64& sample) {
        if (finished || failed) throw ArchiveError("writer is closed or failed");
        if (count == SIZE_MAX) throw ArchiveError("too many samples");
        auto* dst = chunk.data() + table_size + offsets[pending];
        const auto n = encode(sample, std::span<Byte, max_record>(dst, max_record));
        offsets[pending + 1] = static_cast<std::uint16_t>(offsets[pending] + n);
        ++pending;
        ++count;
        if (pending == capacity) {
            failed = true;
            flush_chunk();
            failed = false;
        }
    }

    void finish() {
        if (failed) throw ArchiveError("writer has failed");
        if (finished) return;
        failed = true;
        flush_chunk();
        std::array<Byte, footer_size> footer{};
        store<std::uint64_t>(footer.data(), count);
        store(footer.data() + 8, position);
        store(footer.data() + 16, end_magic);
        Crc32c crc;
        crc.update(directory);
        crc.update(Bytes(footer).first(20));
        store(footer.data() + 20, crc.value());
        write(directory);
        write(footer);
        stream.flush();
        if (owned.is_open()) owned.close();
        if (!stream) throw ArchiveError("archive finalization failed");
        finished = true;
        failed = false;
    }
};

Top64Writer::Top64Writer(const std::filesystem::path& file)
    : impl_(std::make_unique<Impl>(file)) {}
Top64Writer::Top64Writer(std::ostream& output) : impl_(std::make_unique<Impl>(output)) {}

Top64Writer::~Top64Writer() {
    if (!impl_->failed && !impl_->finished) {
        try { finish(); } catch (...) { /* Only explicit finish can report errors. */ }
    }
}

std::size_t Top64Writer::size() const noexcept { return impl_->count; }
void Top64Writer::append(const Top64& sample) { impl_->append(sample); }
void Top64Writer::finish() { impl_->finish(); }

void Top64Reader::validate() {
    if (bytes_.size() < header_size + footer_size) throw ArchiveError("truncated archive");
    const auto* base = bytes_.data();
    check_crc(bytes_.first(header_size));
    if (load<std::uint32_t>(base) != magic || load<std::uint16_t>(base + 4) != version ||
        load<std::uint16_t>(base + 6) != k || load<std::uint32_t>(base + 8) != capacity)
        throw ArchiveError("unsupported TK64 header");

    const auto end = bytes_.size() - footer_size;
    const auto* footer = base + end;
    const auto count = load<std::uint64_t>(footer);
    const auto directory = load<std::uint64_t>(footer + 8);
    const auto chunks = count / capacity + (count % capacity != 0);
    if (load<std::uint32_t>(footer + 16) != end_magic || count > SIZE_MAX ||
        directory < header_size || directory > end || end - directory != chunks * 8)
        throw ArchiveError("invalid TK64 footer");
    count_ = static_cast<std::size_t>(count);
    directory_ = static_cast<std::size_t>(directory);
    check_crc(bytes_.subspan(directory_));

    // Work backwards from the verified directory to bound each chunk before
    // touching its offset table. No file-controlled lengths are allocated.
    auto stop = directory_;
    for (std::size_t c = static_cast<std::size_t>(chunks); c-- > 0;) {
        const auto n = std::min(capacity, count_ - c * capacity);
        const auto table = 2 * (n + 1);
        const auto pos = load<std::uint64_t>(base + directory_ + c * 8);
        if (pos < header_size || pos >= stop || stop - pos < table + 4 ||
            stop - pos > table + n * max_record + 4)
            throw ArchiveError("invalid chunk offset");
        const auto start = static_cast<std::size_t>(pos);
        check_crc(bytes_.subspan(start, stop - start));
        const auto* ptr = base + start;
        if (load<std::uint16_t>(ptr) != 0) throw ArchiveError("invalid first offset");
        std::size_t prev = 0;
        for (std::size_t i = 1; i <= n; ++i) {
            const std::size_t offset = load<std::uint16_t>(ptr + i * 2);
            if (offset < prev + min_record || offset > prev + max_record)
                throw ArchiveError("invalid sample length");
            prev = offset;
        }
        if (prev != stop - start - table - 4) throw ArchiveError("invalid chunk length");
        stop = start;
    }
    if (stop != header_size) throw ArchiveError("unindexed bytes");
}

Top64View Top64Reader::at(std::size_t index) const {
    if (index >= count_) throw std::out_of_range("sample index");
    const auto c = index / capacity;
    const auto n = std::min(capacity, count_ - c * capacity);
    const auto pos = static_cast<std::size_t>(
        load<std::uint64_t>(bytes_.data() + directory_ + c * 8));
    const auto* entry = bytes_.data() + pos + 2 * (index % capacity);
    const std::size_t first = load<std::uint16_t>(entry);
    const std::size_t last = load<std::uint16_t>(entry + 2);
    return Top64View(bytes_.subspan(pos + 2 * (n + 1) + first, last - first));
}

bool Top64Reader::next(Top64& sample) {
    if (cursor_ == count_) return false;
    sample = read(cursor_);
    ++cursor_;
    return true;
}

} // namespace tk64
