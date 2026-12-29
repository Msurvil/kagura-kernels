#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tier_route_trace {

constexpr std::uint16_t kFormatVersion = 2;
constexpr std::size_t kMaxTopK = 32;

/** Execution phase associated with one routing event. */
enum class Phase : std::uint8_t {
    prefill = 0,
    decode = 1,
    Prefill = prefill,
    Decode = decode
};

struct Metadata {
    std::uint32_t num_layers = 0;
    std::uint32_t num_experts = 0;
    std::uint16_t top_k = 0;
    std::uint16_t flags = 0;
};

struct TraceEvent {
    Phase phase = Phase::prefill;
    std::uint32_t step_index = 0;
    std::uint32_t layer_index = 0;
    std::uint32_t token_batch_index = 0;
    std::array<std::uint32_t, kMaxTopK> expert_ids{};
    std::array<float, kMaxTopK> gate_weights{};
};

class TraceSink {
public:
    virtual ~TraceSink() = default;
    virtual bool write(std::span<const std::byte> bytes) = 0;
    virtual bool flush() = 0;
};

/** A sink that stores encoded bytes in memory. It is useful for tests and IPC handoff. */
class MemorySink final : public TraceSink {
public:
    bool write(std::span<const std::byte> bytes) override;
    bool flush() override;
    std::span<const std::byte> data() const noexcept;
    const std::vector<std::byte>& storage() const noexcept;
    void clear();

private:
    std::vector<std::byte> bytes_;
};

/** A sink backed by a binary file. */
class FileSink final : public TraceSink {
public:
    explicit FileSink(const std::string& path);
    ~FileSink() override;
    FileSink(const FileSink&) = delete;
    FileSink& operator=(const FileSink&) = delete;
    bool good() const noexcept;
    bool write(std::span<const std::byte> bytes) override;
    bool flush() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

enum class ReaderError : std::uint8_t {
    none = 0,
    too_small,
    bad_magic,
    unsupported_version,
    invalid_header,
    header_checksum,
    truncated_chunk,
    bad_chunk_magic,
    invalid_chunk_header,
    chunk_checksum,
    malformed_payload,
    invalid_index,
    io_error
};

struct Summary {
    std::vector<double> layer_entropy;
    std::vector<std::uint64_t> top_k_frequency;
    std::uint64_t total_events = 0;
    std::uint64_t prefill_events = 0;
    std::uint64_t decode_events = 0;
};

/**
 * SPSC asynchronous recorder. One producer may call record_event while the
 * background consumer serializes chunks to the supplied sink.
 */
class TraceRecorder {
public:
    TraceRecorder(Metadata metadata, TraceSink& sink, std::size_t ring_capacity = 4096,
                  std::size_t chunk_event_limit = 1024);
    TraceRecorder(Metadata metadata, std::unique_ptr<TraceSink> sink,
                  std::size_t ring_capacity = 4096, std::size_t chunk_event_limit = 1024);
    TraceRecorder(Metadata metadata, const std::string& path, std::size_t ring_capacity = 4096,
                  std::size_t chunk_event_limit = 1024);
    ~TraceRecorder();

    TraceRecorder(const TraceRecorder&) = delete;
    TraceRecorder& operator=(const TraceRecorder&) = delete;

    /** Returns false when the ring is full or arguments violate the schema. */
    bool record_event(Phase phase, std::uint32_t step_index, std::uint32_t layer_index,
                      std::uint32_t token_batch_index, std::span<const std::uint32_t> expert_ids,
                      std::span<const float> gate_weights) noexcept;
    bool record_event(const TraceEvent& event) noexcept;

    /** Wait until the ring is empty and all complete chunks are written. */
    void flush();
    /** Stop the consumer, write the EOF index chunk, and flush the sink. */
    void stop();

    std::uint64_t dropped_events() const noexcept;
    std::uint64_t recorded_events() const noexcept;
    std::uint64_t encoded_bytes() const noexcept;
    bool good() const noexcept;
    const Metadata& metadata() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/** Streaming reader over an existing byte span. The span must outlive the reader. */
class TraceReader {
public:
    explicit TraceReader(std::span<const std::byte> bytes);
    static std::optional<TraceReader> from_file(const std::string& path);

    TraceReader(TraceReader&&) noexcept;
    TraceReader& operator=(TraceReader&&) noexcept;
    TraceReader(const TraceReader&) = delete;
    TraceReader& operator=(const TraceReader&) = delete;
    ~TraceReader();

    bool valid() const noexcept;
    ReaderError error() const noexcept;
    std::string_view error_message() const noexcept;
    const Metadata& metadata() const noexcept;
    std::size_t frame_count() const noexcept;
    std::uint64_t event_count() const noexcept;

    /** Position at the first event in a chunk frame. */
    bool seek_frame(std::size_t frame_index) noexcept;
    void rewind() noexcept;
    bool next(TraceEvent& event) noexcept;
    Summary summarize() const;

private:
    struct Frame;
    void parse();
    bool decode_event(TraceEvent& event) noexcept;
    bool decode_varint(std::uint64_t& value) noexcept;
    bool decode_signed(std::int64_t& value) noexcept;
    bool begin_frame(std::size_t frame_index) noexcept;

    std::vector<std::byte> owned_;
    std::span<const std::byte> bytes_{};
    Metadata metadata_{};
    ReaderError error_ = ReaderError::none;
    std::vector<Frame> frames_;
    std::size_t cursor_frame_ = 0;
    std::uint32_t cursor_event_ = 0;
    std::size_t cursor_pos_ = 0;
    std::uint32_t previous_step_ = 0;
    std::uint32_t previous_layer_ = 0;
    std::uint32_t previous_token_ = 0;
    std::array<std::uint32_t, kMaxTopK> previous_experts_{};
};

/** CRC32C Castagnoli, exposed for format tooling and deterministic tests. */
std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;
/** FNV-1a 32-bit checksum used alongside CRC32C in each format block. */
std::uint32_t fnv1a32(std::span<const std::byte> bytes) noexcept;

} // namespace tier_route_trace
