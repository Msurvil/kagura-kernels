#include "tier_route_trace/trv2.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tier_route_trace {
namespace {

constexpr std::size_t kFileHeaderBytes = 32;
constexpr std::size_t kChunkHeaderBytes = 40;
constexpr std::uint8_t kDataChunk = 1;
constexpr std::uint8_t kIndexChunk = 2;

void put_u16(std::vector<std::byte>& out, std::uint16_t value) {
    out.push_back(static_cast<std::byte>(value & 0xffu));
    out.push_back(static_cast<std::byte>((value >> 8u) & 0xffu));
}
void put_u32(std::vector<std::byte>& out, std::uint32_t value) {
    for (unsigned i = 0; i != 4; ++i) {
        out.push_back(static_cast<std::byte>((value >> (8u * i)) & 0xffu));
    }
}
void put_u64(std::vector<std::byte>& out, std::uint64_t value) {
    for (unsigned i = 0; i != 8; ++i) {
        out.push_back(static_cast<std::byte>((value >> (8u * i)) & 0xffu));
    }
}

bool get_u16(std::span<const std::byte> bytes, std::size_t pos, std::uint16_t& value) {
    if (pos + 2 > bytes.size()) return false;
    value = static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes[pos])) |
            static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes[pos + 1]) << 8u);
    return true;
}
bool get_u32(std::span<const std::byte> bytes, std::size_t pos, std::uint32_t& value) {
    if (pos + 4 > bytes.size()) return false;
    value = 0;
    for (unsigned i = 0; i != 4; ++i) {
        value |= static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[pos + i])) << (8u * i);
    }
    return true;
}
bool get_u64(std::span<const std::byte> bytes, std::size_t pos, std::uint64_t& value) {
    if (pos + 8 > bytes.size()) return false;
    value = 0;
    for (unsigned i = 0; i != 8; ++i) {
        value |= static_cast<std::uint64_t>(std::to_integer<unsigned>(bytes[pos + i])) << (8u * i);
    }
    return true;
}

std::uint64_t zigzag_encode(std::int64_t value) noexcept {
    return (static_cast<std::uint64_t>(value) << 1u) ^
           static_cast<std::uint64_t>(-(value < 0));
}
std::int64_t zigzag_decode(std::uint64_t value) noexcept {
    return static_cast<std::int64_t>((value >> 1u) ^ (~(value & 1u) + 1u));
}
void put_varint(std::vector<std::byte>& out, std::uint64_t value) {
    while (value >= 0x80u) {
        out.push_back(static_cast<std::byte>((value & 0x7fu) | 0x80u));
        value >>= 7u;
    }
    out.push_back(static_cast<std::byte>(value));
}

bool valid_metadata(const Metadata& metadata) noexcept {
    return metadata.num_layers != 0 && metadata.num_experts != 0 && metadata.top_k != 0 &&
           metadata.top_k <= kMaxTopK;
}

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    for (const std::byte byte : bytes) {
        crc ^= static_cast<std::uint32_t>(std::to_integer<unsigned char>(byte));
        for (unsigned bit = 0; bit != 8; ++bit) {
            const std::uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1u) ^ (0x82f63b78u & mask);
        }
    }
    return ~crc;
}

std::uint32_t fnv1a32(std::span<const std::byte> bytes) noexcept {
    std::uint32_t hash = 2166136261u;
    for (const std::byte byte : bytes) {
        hash ^= static_cast<std::uint32_t>(std::to_integer<unsigned char>(byte));
        hash *= 16777619u;
    }
    return hash;
}

bool MemorySink::write(std::span<const std::byte> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
    return true;
}
bool MemorySink::flush() { return true; }
std::span<const std::byte> MemorySink::data() const noexcept { return bytes_; }
const std::vector<std::byte>& MemorySink::storage() const noexcept { return bytes_; }
void MemorySink::clear() { bytes_.clear(); }

struct FileSink::Impl {
    std::ofstream file;
    explicit Impl(const std::string& path) : file(path, std::ios::binary | std::ios::trunc) {}
};
FileSink::FileSink(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
FileSink::~FileSink() = default;
bool FileSink::good() const noexcept { return impl_ && impl_->file.good(); }
bool FileSink::write(std::span<const std::byte> bytes) {
    if (!good()) return false;
    impl_->file.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
    return impl_->file.good();
}
bool FileSink::flush() {
    if (!good()) return false;
    impl_->file.flush();
    return impl_->file.good();
}

namespace {

struct ChunkIndexEntry {
    std::uint32_t sequence = 0;
    std::uint64_t offset = 0;
    std::uint64_t frame_start = 0;
    std::uint32_t event_count = 0;
    std::uint32_t payload_bytes = 0;
};

std::vector<std::byte> make_header(const Metadata& metadata) {
    std::vector<std::byte> header;
    header.reserve(kFileHeaderBytes);
    header.push_back(std::byte{'T'});
    header.push_back(std::byte{'R'});
    header.push_back(std::byte{'V'});
    header.push_back(std::byte{'2'});
    put_u16(header, kFormatVersion);
    put_u16(header, static_cast<std::uint16_t>(kFileHeaderBytes));
    put_u32(header, metadata.num_layers);
    put_u32(header, metadata.num_experts);
    put_u16(header, metadata.top_k);
    put_u16(header, metadata.flags);
    put_u32(header, 0);
    const auto first = std::span<const std::byte>(header.data(), header.size());
    put_u32(header, crc32c(first));
    put_u32(header, fnv1a32(first));
    return header;
}

std::vector<std::byte> make_chunk_header(std::uint8_t type, std::uint32_t sequence,
                                         std::uint32_t event_count, std::uint32_t payload_bytes,
                                         std::uint32_t raw_bytes, std::uint64_t frame_start,
                                         std::uint32_t crc, std::uint32_t fnv) {
    std::vector<std::byte> header;
    header.reserve(kChunkHeaderBytes);
    header.push_back(std::byte{'C'});
    header.push_back(std::byte{'H'});
    header.push_back(std::byte{'K'});
    header.push_back(std::byte{'2'});
    header.push_back(static_cast<std::byte>(type));
    header.push_back(std::byte{0});
    put_u16(header, static_cast<std::uint16_t>(kChunkHeaderBytes));
    put_u32(header, sequence);
    put_u32(header, event_count);
    put_u32(header, payload_bytes);
    put_u32(header, raw_bytes);
    put_u64(header, frame_start);
    put_u32(header, crc);
    put_u32(header, fnv);
    return header;
}

void encode_signed(std::vector<std::byte>& payload, std::uint32_t current,
                   std::uint32_t previous) {
    const std::int64_t delta = static_cast<std::int64_t>(current) -
                               static_cast<std::int64_t>(previous);
    put_varint(payload, zigzag_encode(delta));
}

std::uint16_t quantize_weight(float weight) noexcept {
    if (!(weight > 0.0f)) return 0;
    if (weight >= 1.0f) return 65535u;
    const float scaled = weight * 65535.0f;
    return static_cast<std::uint16_t>(scaled + 0.5f);
}

} // namespace

struct TraceRecorder::Impl {
    struct Slot {
        TraceEvent event;
    };

    Metadata metadata;
    TraceSink* sink = nullptr;
    std::unique_ptr<TraceSink> owned_sink;
    std::size_t ring_capacity = 0;
    std::size_t chunk_event_limit = 0;
    std::unique_ptr<Slot[]> ring;
    std::atomic<std::size_t> head{0};
    std::atomic<std::size_t> tail{0};
    std::atomic<std::uint64_t> dropped{0};
    std::atomic<std::uint64_t> recorded{0};
    std::atomic<std::uint64_t> encoded{0};
    std::atomic<bool> stopping{false};
    std::atomic<bool> stopped{false};
    std::atomic<bool> draining{false};
    std::atomic<bool> flush_requested{false};
    std::atomic<bool> io_good{true};
    std::thread worker;
    std::uint32_t sequence = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t total_events = 0;
    std::vector<ChunkIndexEntry> index;

    Impl(Metadata value, TraceSink& output, std::size_t capacity, std::size_t limit)
        : metadata(value), sink(&output), ring_capacity(std::max<std::size_t>(capacity, 2)),
          chunk_event_limit(std::max<std::size_t>(limit, 1)),
          ring(std::make_unique<Slot[]>(ring_capacity)) {
        if (!valid_metadata(metadata)) {
            io_good.store(false, std::memory_order_relaxed);
            return;
        }
        const auto header = make_header(metadata);
        if (!sink->write(header)) {
            io_good.store(false, std::memory_order_relaxed);
            return;
        }
        file_offset = header.size();
        encoded.store(file_offset, std::memory_order_relaxed);
        worker = std::thread([this] { consume(); });
    }

    Impl(Metadata value, std::unique_ptr<TraceSink> output, std::size_t capacity,
         std::size_t limit)
        : metadata(value), sink(output.get()), owned_sink(std::move(output)),
          ring_capacity(std::max<std::size_t>(capacity, 2)),
          chunk_event_limit(std::max<std::size_t>(limit, 1)),
          ring(std::make_unique<Slot[]>(ring_capacity)) {
        if (!valid_metadata(metadata) || sink == nullptr) {
            io_good.store(false, std::memory_order_relaxed);
            return;
        }
        const auto header = make_header(metadata);
        if (!sink->write(header)) {
            io_good.store(false, std::memory_order_relaxed);
            return;
        }
        file_offset = header.size();
        encoded.store(file_offset, std::memory_order_relaxed);
        worker = std::thread([this] { consume(); });
    }

    ~Impl() { stop(); }

    bool push(const TraceEvent& event) noexcept {
        if (stopped.load(std::memory_order_acquire) || !io_good.load(std::memory_order_relaxed)) {
            dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const std::size_t current = head.load(std::memory_order_relaxed);
        const std::size_t next = (current + 1) % ring_capacity;
        if (next == tail.load(std::memory_order_acquire)) {
            dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        ring[current].event = event;
        head.store(next, std::memory_order_release);
        recorded.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void consume() {
        std::vector<TraceEvent> batch;
        batch.reserve(chunk_event_limit);
        for (;;) {
            batch.clear();
            draining.store(false, std::memory_order_release);
            while (batch.size() < chunk_event_limit) {
                const std::size_t current = tail.load(std::memory_order_relaxed);
                const std::size_t available = head.load(std::memory_order_acquire);
                if (current != available) {
                    if (batch.empty()) draining.store(true, std::memory_order_release);
                    batch.push_back(ring[current].event);
                    tail.store((current + 1) % ring_capacity, std::memory_order_release);
                    continue;
                }
                if (stopping.load(std::memory_order_acquire) ||
                    flush_requested.load(std::memory_order_acquire)) {
                    break;
                }
                std::this_thread::yield();
            }
            if (batch.empty()) {
                if (stopping.load(std::memory_order_acquire) &&
                    tail.load(std::memory_order_acquire) == head.load(std::memory_order_acquire)) {
                    break;
                }
                std::this_thread::yield();
                continue;
            }
            write_chunk(batch);
            draining.store(false, std::memory_order_release);
        }
        draining.store(false, std::memory_order_release);
    }

    void write_chunk(const std::vector<TraceEvent>& events) {
        std::vector<std::byte> payload;
        payload.reserve(events.size() * (16u + metadata.top_k * 3u));
        std::uint32_t previous_step = 0;
        std::uint32_t previous_layer = 0;
        std::uint32_t previous_token = 0;
        std::array<std::uint32_t, kMaxTopK> previous_experts{};
        for (const TraceEvent& event : events) {
            payload.push_back(static_cast<std::byte>(event.phase));
            encode_signed(payload, event.step_index, previous_step);
            encode_signed(payload, event.layer_index, previous_layer);
            encode_signed(payload, event.token_batch_index, previous_token);
            previous_step = event.step_index;
            previous_layer = event.layer_index;
            previous_token = event.token_batch_index;
            for (std::size_t i = 0; i < metadata.top_k; ++i) {
                encode_signed(payload, event.expert_ids[i], previous_experts[i]);
                previous_experts[i] = event.expert_ids[i];
            }
            for (std::size_t i = 0; i < metadata.top_k; ++i) {
                const std::uint16_t q = quantize_weight(event.gate_weights[i]);
                payload.push_back(static_cast<std::byte>(q & 0xffu));
                payload.push_back(static_cast<std::byte>(q >> 8u));
            }
        }
        const std::uint32_t crc = crc32c(payload);
        const std::uint32_t fnv = fnv1a32(payload);
        const std::uint32_t raw_bytes = static_cast<std::uint32_t>(events.size() *
            (1u + 12u + static_cast<std::uint32_t>(metadata.top_k) * 6u));
        const std::uint64_t frame_start = total_events;
        const std::uint64_t frame_offset = file_offset;
        const auto header = make_chunk_header(kDataChunk, sequence++,
                                              static_cast<std::uint32_t>(events.size()),
                                              static_cast<std::uint32_t>(payload.size()), raw_bytes,
                                              frame_start, crc, fnv);
        if (!sink->write(header) || !sink->write(payload)) {
            io_good.store(false, std::memory_order_release);
            return;
        }
        index.push_back(ChunkIndexEntry{sequence - 1, frame_offset, frame_start,
                                        static_cast<std::uint32_t>(events.size()),
                                        static_cast<std::uint32_t>(payload.size())});
        file_offset += header.size() + payload.size();
        encoded.store(file_offset, std::memory_order_release);
        total_events += events.size();
    }

    void write_index() {
        if (!io_good.load(std::memory_order_acquire) || !sink) return;
        std::vector<std::byte> payload;
        payload.reserve(index.size() * 32u);
        for (const ChunkIndexEntry& entry : index) {
            put_u32(payload, entry.sequence);
            put_u32(payload, 0);
            put_u64(payload, entry.offset);
            put_u64(payload, entry.frame_start);
            put_u32(payload, entry.event_count);
            put_u32(payload, entry.payload_bytes);
        }
        const auto header = make_chunk_header(kIndexChunk, sequence++,
                                              static_cast<std::uint32_t>(index.size()),
                                              static_cast<std::uint32_t>(payload.size()), 0,
                                              total_events, crc32c(payload), fnv1a32(payload));
        if (!sink->write(header) || !sink->write(payload) || !sink->flush()) {
            io_good.store(false, std::memory_order_release);
            return;
        }
        file_offset += header.size() + payload.size();
        encoded.store(file_offset, std::memory_order_release);
    }

    void stop() {
        if (stopped.exchange(true, std::memory_order_acq_rel)) return;
        if (worker.joinable()) {
            stopping.store(true, std::memory_order_release);
            worker.join();
            write_index();
        }
    }
};

TraceRecorder::TraceRecorder(Metadata metadata, TraceSink& sink, std::size_t ring_capacity,
                             std::size_t chunk_event_limit)
    : impl_(std::make_unique<Impl>(metadata, sink, ring_capacity, chunk_event_limit)) {}
TraceRecorder::TraceRecorder(Metadata metadata, std::unique_ptr<TraceSink> sink,
                             std::size_t ring_capacity, std::size_t chunk_event_limit)
    : impl_(std::make_unique<Impl>(metadata, std::move(sink), ring_capacity, chunk_event_limit)) {}
TraceRecorder::TraceRecorder(Metadata metadata, const std::string& path, std::size_t ring_capacity,
                             std::size_t chunk_event_limit)
    : impl_(std::make_unique<Impl>(metadata, std::make_unique<FileSink>(path), ring_capacity,
                                   chunk_event_limit)) {}
TraceRecorder::~TraceRecorder() = default;

bool TraceRecorder::record_event(Phase phase, std::uint32_t step_index, std::uint32_t layer_index,
                                 std::uint32_t token_batch_index,
                                 std::span<const std::uint32_t> expert_ids,
                                 std::span<const float> gate_weights) noexcept {
    if (!impl_ || phase > Phase::decode || expert_ids.size() != impl_->metadata.top_k ||
        gate_weights.size() != impl_->metadata.top_k || expert_ids.size() > kMaxTopK ||
        layer_index >= impl_->metadata.num_layers) {
        if (impl_) impl_->dropped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    TraceEvent event;
    event.phase = phase;
    event.step_index = step_index;
    event.layer_index = layer_index;
    event.token_batch_index = token_batch_index;
    for (std::size_t i = 0; i < expert_ids.size(); ++i) {
        if (expert_ids[i] >= impl_->metadata.num_experts) {
            impl_->dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        event.expert_ids[i] = expert_ids[i];
        event.gate_weights[i] = gate_weights[i];
    }
    return impl_->push(event);
}

bool TraceRecorder::record_event(const TraceEvent& event) noexcept {
    if (!impl_ || event.phase > Phase::decode || event.layer_index >= impl_->metadata.num_layers) {
        if (impl_) impl_->dropped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (std::size_t i = 0; i < impl_->metadata.top_k; ++i) {
        if (event.expert_ids[i] >= impl_->metadata.num_experts) {
            impl_->dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    return impl_->push(event);
}

void TraceRecorder::flush() {
    if (!impl_ || !impl_->worker.joinable()) return;
    impl_->flush_requested.store(true, std::memory_order_release);
    while (impl_->tail.load(std::memory_order_acquire) != impl_->head.load(std::memory_order_acquire) ||
           impl_->draining.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    if (impl_->sink) impl_->sink->flush();
    impl_->flush_requested.store(false, std::memory_order_release);
}
void TraceRecorder::stop() { if (impl_) impl_->stop(); }
std::uint64_t TraceRecorder::dropped_events() const noexcept {
    return impl_ ? impl_->dropped.load(std::memory_order_relaxed) : 0;
}
std::uint64_t TraceRecorder::recorded_events() const noexcept {
    return impl_ ? impl_->recorded.load(std::memory_order_relaxed) : 0;
}
std::uint64_t TraceRecorder::encoded_bytes() const noexcept {
    return impl_ ? impl_->encoded.load(std::memory_order_acquire) : 0;
}
bool TraceRecorder::good() const noexcept {
    return impl_ && impl_->io_good.load(std::memory_order_acquire);
}
const Metadata& TraceRecorder::metadata() const noexcept {
    static const Metadata empty{};
    return impl_ ? impl_->metadata : empty;
}

struct TraceReader::Frame {
    std::size_t payload_offset = 0;
    std::uint32_t sequence = 0;
    std::uint32_t event_count = 0;
    std::uint64_t frame_start = 0;
    std::uint32_t payload_bytes = 0;
};

TraceReader::TraceReader(std::span<const std::byte> bytes) : bytes_(bytes) { parse(); }
TraceReader::~TraceReader() = default;
TraceReader::TraceReader(TraceReader&& other) noexcept
    : owned_(std::move(other.owned_)), bytes_(other.bytes_), metadata_(other.metadata_),
      error_(other.error_), frames_(std::move(other.frames_)), cursor_frame_(other.cursor_frame_),
      cursor_event_(other.cursor_event_), cursor_pos_(other.cursor_pos_),
      previous_step_(other.previous_step_), previous_layer_(other.previous_layer_),
      previous_token_(other.previous_token_), previous_experts_(other.previous_experts_) {
    if (!owned_.empty()) bytes_ = owned_;
}
TraceReader& TraceReader::operator=(TraceReader&& other) noexcept {
    if (this == &other) return *this;
    owned_ = std::move(other.owned_);
    bytes_ = other.bytes_;
    metadata_ = other.metadata_;
    error_ = other.error_;
    frames_ = std::move(other.frames_);
    cursor_frame_ = other.cursor_frame_;
    cursor_event_ = other.cursor_event_;
    cursor_pos_ = other.cursor_pos_;
    previous_step_ = other.previous_step_;
    previous_layer_ = other.previous_layer_;
    previous_token_ = other.previous_token_;
    previous_experts_ = other.previous_experts_;
    if (!owned_.empty()) bytes_ = owned_;
    return *this;
}

std::optional<TraceReader> TraceReader::from_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return std::nullopt;
    const std::streamsize size = file.tellg();
    if (size < 0) return std::nullopt;
    file.seekg(0, std::ios::beg);
    TraceReader reader(std::span<const std::byte>{});
    reader.owned_.resize(static_cast<std::size_t>(size));
    if (size != 0) {
        file.read(reinterpret_cast<char*>(reader.owned_.data()), size);
        if (!file) return std::nullopt;
    }
    reader.bytes_ = reader.owned_;
    reader.error_ = ReaderError::none;
    reader.frames_.clear();
    reader.parse();
    return reader;
}

void TraceReader::parse() {
    frames_.clear();
    cursor_frame_ = cursor_event_ = cursor_pos_ = 0;
    if (bytes_.size() < kFileHeaderBytes) {
        error_ = ReaderError::too_small;
        return;
    }
    if (bytes_[0] != std::byte{'T'} || bytes_[1] != std::byte{'R'} || bytes_[2] != std::byte{'V'} ||
        bytes_[3] != std::byte{'2'}) {
        error_ = ReaderError::bad_magic;
        return;
    }
    std::uint16_t version = 0;
    std::uint16_t header_bytes = 0;
    if (!get_u16(bytes_, 4, version) || !get_u16(bytes_, 6, header_bytes)) {
        error_ = ReaderError::invalid_header;
        return;
    }
    if (version != kFormatVersion) {
        error_ = ReaderError::unsupported_version;
        return;
    }
    if (header_bytes != kFileHeaderBytes || header_bytes > bytes_.size()) {
        error_ = ReaderError::invalid_header;
        return;
    }
    if (!get_u32(bytes_, 8, metadata_.num_layers) || !get_u32(bytes_, 12, metadata_.num_experts) ||
        !get_u16(bytes_, 16, metadata_.top_k) || !get_u16(bytes_, 18, metadata_.flags) ||
        !valid_metadata(metadata_)) {
        error_ = ReaderError::invalid_header;
        return;
    }
    std::uint32_t stored_crc = 0;
    std::uint32_t stored_fnv = 0;
    if (!get_u32(bytes_, 24, stored_crc) || !get_u32(bytes_, 28, stored_fnv)) {
        error_ = ReaderError::invalid_header;
        return;
    }
    const auto header_span = bytes_.subspan(0, 24);
    if (stored_crc != crc32c(header_span) || stored_fnv != fnv1a32(header_span)) {
        error_ = ReaderError::header_checksum;
        return;
    }

    std::size_t offset = header_bytes;
    bool saw_index = false;
    while (offset < bytes_.size()) {
        if (bytes_.size() - offset < kChunkHeaderBytes) {
            error_ = ReaderError::truncated_chunk;
            return;
        }
        if (bytes_[offset] != std::byte{'C'} || bytes_[offset + 1] != std::byte{'H'} ||
            bytes_[offset + 2] != std::byte{'K'} || bytes_[offset + 3] != std::byte{'2'}) {
            error_ = ReaderError::bad_chunk_magic;
            return;
        }
        const auto chunk = bytes_.subspan(offset, kChunkHeaderBytes);
        std::uint8_t type = std::to_integer<std::uint8_t>(chunk[4]);
        std::uint16_t chunk_header_bytes = 0;
        std::uint32_t sequence = 0, count = 0, payload_bytes = 0, raw_bytes = 0;
        std::uint64_t frame_start = 0;
        std::uint32_t stored_chunk_crc = 0, stored_chunk_fnv = 0;
        if (!get_u16(chunk, 6, chunk_header_bytes) || !get_u32(chunk, 8, sequence) ||
            !get_u32(chunk, 12, count) || !get_u32(chunk, 16, payload_bytes) ||
            !get_u32(chunk, 20, raw_bytes) || !get_u64(chunk, 24, frame_start) ||
            !get_u32(chunk, 32, stored_chunk_crc) || !get_u32(chunk, 36, stored_chunk_fnv) ||
            chunk_header_bytes != kChunkHeaderBytes) {
            error_ = ReaderError::invalid_chunk_header;
            return;
        }
        (void)sequence;
        (void)raw_bytes;
        if (payload_bytes > bytes_.size() - offset - kChunkHeaderBytes) {
            error_ = ReaderError::truncated_chunk;
            return;
        }
        const std::size_t payload_offset = offset + kChunkHeaderBytes;
        const auto payload = bytes_.subspan(payload_offset, payload_bytes);
        if (stored_chunk_crc != crc32c(payload) || stored_chunk_fnv != fnv1a32(payload)) {
            error_ = ReaderError::chunk_checksum;
            return;
        }
        if (type == kDataChunk) {
            if (count == 0) {
                error_ = ReaderError::invalid_chunk_header;
                return;
            }
            if (saw_index || (!frames_.empty() &&
                              (frames_.back().sequence == std::numeric_limits<std::uint32_t>::max() ||
                               sequence != frames_.back().sequence + 1u ||
                               frame_start != frames_.back().frame_start + frames_.back().event_count))) {
                error_ = ReaderError::invalid_index;
                return;
            }
            frames_.push_back(Frame{payload_offset, sequence, count, frame_start, payload_bytes});
        } else if (type == kIndexChunk) {
            if (saw_index || offset + kChunkHeaderBytes + payload_bytes != bytes_.size()) {
                error_ = ReaderError::invalid_index;
                return;
            }
            saw_index = true;
            if ((!frames_.empty() && (frames_.back().sequence == std::numeric_limits<std::uint32_t>::max() ||
                                sequence != frames_.back().sequence + 1u)) ||
                (frames_.empty() && sequence != 0u) ||
                count > std::numeric_limits<std::size_t>::max() / 32u ||
                payload.size() != static_cast<std::size_t>(count) * 32u) {
                error_ = ReaderError::invalid_index;
                return;
            }
            if (count != frames_.size()) {
                error_ = ReaderError::invalid_index;
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t p = i * 32u;
                std::uint32_t index_sequence = 0, index_count = 0, index_payload = 0;
                std::uint64_t index_offset = 0, index_start = 0;
                if (!get_u32(payload, p, index_sequence) || !get_u64(payload, p + 8, index_offset) ||
                    !get_u64(payload, p + 16, index_start) || !get_u32(payload, p + 24, index_count) ||
                    !get_u32(payload, p + 28, index_payload) || frames_[i].payload_offset < kChunkHeaderBytes ||
                    index_sequence != frames_[i].sequence ||
                    index_offset != frames_[i].payload_offset - kChunkHeaderBytes ||
                    index_start != frames_[i].frame_start || index_count != frames_[i].event_count ||
                    index_payload != frames_[i].payload_bytes) {
                    error_ = ReaderError::invalid_index;
                    return;
                }
            }
        } else {
            error_ = ReaderError::invalid_chunk_header;
            return;
        }
        offset = payload_offset + payload_bytes;
    }
    if (!saw_index) {
        error_ = ReaderError::invalid_index;
        return;
    }
    error_ = ReaderError::none;
    rewind();
}

bool TraceReader::valid() const noexcept { return error_ == ReaderError::none; }
ReaderError TraceReader::error() const noexcept { return error_; }
std::string_view TraceReader::error_message() const noexcept {
    switch (error_) {
        case ReaderError::none: return "none";
        case ReaderError::too_small: return "file is too small";
        case ReaderError::bad_magic: return "bad TRV2 magic";
        case ReaderError::unsupported_version: return "unsupported format version";
        case ReaderError::invalid_header: return "invalid file header";
        case ReaderError::header_checksum: return "file header checksum mismatch";
        case ReaderError::truncated_chunk: return "truncated chunk";
        case ReaderError::bad_chunk_magic: return "bad chunk magic";
        case ReaderError::invalid_chunk_header: return "invalid chunk header";
        case ReaderError::chunk_checksum: return "chunk checksum mismatch";
        case ReaderError::malformed_payload: return "malformed event payload";
        case ReaderError::invalid_index: return "invalid EOF chunk index";
        case ReaderError::io_error: return "I/O error";
    }
    return "unknown reader error";
}
const Metadata& TraceReader::metadata() const noexcept { return metadata_; }
std::size_t TraceReader::frame_count() const noexcept { return frames_.size(); }
std::uint64_t TraceReader::event_count() const noexcept {
    std::uint64_t total = 0;
    for (const Frame& frame : frames_) total += frame.event_count;
    return total;
}

bool TraceReader::begin_frame(std::size_t frame_index) noexcept {
    if (frame_index >= frames_.size()) return false;
    cursor_frame_ = frame_index;
    cursor_event_ = 0;
    cursor_pos_ = frames_[frame_index].payload_offset;
    previous_step_ = previous_layer_ = previous_token_ = 0;
    previous_experts_.fill(0);
    return true;
}
bool TraceReader::seek_frame(std::size_t frame_index) noexcept {
    if (!valid()) return false;
    return begin_frame(frame_index);
}
void TraceReader::rewind() noexcept {
    if (frames_.empty()) {
        cursor_frame_ = cursor_event_ = cursor_pos_ = 0;
        return;
    }
    begin_frame(0);
}

bool TraceReader::decode_varint(std::uint64_t& value) noexcept {
    if (cursor_frame_ >= frames_.size()) return false;
    const Frame& frame = frames_[cursor_frame_];
    const std::size_t end = frame.payload_offset + frame.payload_bytes;
    value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        if (cursor_pos_ >= end) return false;
        const std::uint8_t byte = std::to_integer<std::uint8_t>(bytes_[cursor_pos_++]);
        if (shift == 63 && (byte & 0xfeu) != 0) return false;
        value |= static_cast<std::uint64_t>(byte & 0x7fu) << shift;
        if ((byte & 0x80u) == 0) return true;
    }
    return false;
}
bool TraceReader::decode_signed(std::int64_t& value) noexcept {
    std::uint64_t encoded = 0;
    if (!decode_varint(encoded)) return false;
    value = zigzag_decode(encoded);
    return true;
}

bool TraceReader::decode_event(TraceEvent& event) noexcept {
    if (cursor_frame_ >= frames_.size()) return false;
    const Frame& frame = frames_[cursor_frame_];
    const std::size_t end = frame.payload_offset + frame.payload_bytes;
    if (cursor_pos_ >= end) return false;
    const std::uint8_t phase = std::to_integer<std::uint8_t>(bytes_[cursor_pos_++]);
    if (phase > static_cast<std::uint8_t>(Phase::decode)) return false;
    std::int64_t delta = 0;
    auto decode_field = [&](std::uint32_t previous, std::uint32_t& current) noexcept {
        if (!decode_signed(delta)) return false;
        const std::int64_t candidate = static_cast<std::int64_t>(previous) + delta;
        if (candidate < 0 || candidate > std::numeric_limits<std::uint32_t>::max()) return false;
        current = static_cast<std::uint32_t>(candidate);
        return true;
    };
    event.phase = static_cast<Phase>(phase);
    if (!decode_field(previous_step_, event.step_index) ||
        !decode_field(previous_layer_, event.layer_index) ||
        !decode_field(previous_token_, event.token_batch_index) ||
        event.layer_index >= metadata_.num_layers) {
        return false;
    }
    previous_step_ = event.step_index;
    previous_layer_ = event.layer_index;
    previous_token_ = event.token_batch_index;
    for (std::size_t i = 0; i < metadata_.top_k; ++i) {
        if (!decode_field(previous_experts_[i], event.expert_ids[i]) ||
            event.expert_ids[i] >= metadata_.num_experts) return false;
        previous_experts_[i] = event.expert_ids[i];
    }
    for (std::size_t i = 0; i < metadata_.top_k; ++i) {
        if (cursor_pos_ + 2 > end) return false;
        const std::uint16_t q = static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes_[cursor_pos_])) |
                                static_cast<std::uint16_t>(std::to_integer<unsigned>(bytes_[cursor_pos_ + 1]) << 8u);
        cursor_pos_ += 2;
        event.gate_weights[i] = static_cast<float>(q) / 65535.0f;
    }
    ++cursor_event_;
    return true;
}

bool TraceReader::next(TraceEvent& event) noexcept {
    if (!valid()) return false;
    for (;;) {
        if (cursor_frame_ >= frames_.size()) return false;
        const Frame& frame = frames_[cursor_frame_];
        if (cursor_event_ >= frame.event_count) {
            const std::size_t end = frame.payload_offset + frame.payload_bytes;
            if (cursor_pos_ != end) {
                error_ = ReaderError::malformed_payload;
                return false;
            }
            if (!begin_frame(cursor_frame_ + 1)) return false;
            continue;
        }
        if (!decode_event(event)) {
            error_ = ReaderError::malformed_payload;
            return false;
        }
        return true;
    }
}

Summary TraceReader::summarize() const {
    Summary summary;
    if (!valid()) return summary;
    summary.layer_entropy.assign(metadata_.num_layers, 0.0);
    summary.top_k_frequency.assign(metadata_.num_experts, 0);
    const std::size_t total_counts = static_cast<std::size_t>(metadata_.num_layers) * metadata_.num_experts;
    if (metadata_.num_layers != 0 && total_counts / metadata_.num_layers != metadata_.num_experts) return summary;
    std::vector<std::uint64_t> layer_counts(total_counts, 0);
    TraceReader copy(bytes_);
    TraceEvent event;
    while (copy.next(event)) {
        ++summary.total_events;
        if (event.phase == Phase::prefill) ++summary.prefill_events;
        else ++summary.decode_events;
        const std::size_t layer_base = static_cast<std::size_t>(event.layer_index) * metadata_.num_experts;
        for (std::size_t i = 0; i < metadata_.top_k; ++i) {
            ++summary.top_k_frequency[event.expert_ids[i]];
            ++layer_counts[layer_base + event.expert_ids[i]];
        }
    }
    for (std::size_t layer = 0; layer < metadata_.num_layers; ++layer) {
        std::uint64_t total = 0;
        for (std::size_t expert = 0; expert < metadata_.num_experts; ++expert)
            total += layer_counts[layer * metadata_.num_experts + expert];
        if (total == 0) continue;
        double entropy = 0.0;
        for (std::size_t expert = 0; expert < metadata_.num_experts; ++expert) {
            const auto count = layer_counts[layer * metadata_.num_experts + expert];
            if (count != 0) {
                const double p = static_cast<double>(count) / static_cast<double>(total);
                entropy -= p * std::log2(p);
            }
        }
        summary.layer_entropy[layer] = entropy;
    }
    return summary;
}

} // namespace tier_route_trace
