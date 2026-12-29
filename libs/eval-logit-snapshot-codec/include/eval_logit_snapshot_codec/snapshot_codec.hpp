#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace eval_logit_snapshot_codec {

inline constexpr std::uint16_t kMinTopK = 16;
inline constexpr std::uint16_t kMaxTopK = 256;
inline constexpr std::uint16_t kDefaultTopK = 64;
inline constexpr std::uint32_t kFormatVersion = 1;

// Values are encoded independently of token-id compression.
enum class ValueEncoding : std::uint8_t {
  FP32 = 0,
  FP16 = 1,
  DeltaFixed16 = 2,
};

enum class LogsumexpEncoding : std::uint8_t {
  FP32 = 0,
  FP64 = 1,
};

struct WriterOptions {
  std::uint16_t top_k = kDefaultTopK;
  ValueEncoding value_encoding = ValueEncoding::FP32;
  LogsumexpEncoding logsumexp_encoding = LogsumexpEncoding::FP64;
};

struct Snapshot {
  std::uint64_t prompt_id = 0;
  // prompt_hash is the on-disk key. If it is zero, prompt_id is used.
  std::uint64_t prompt_hash = 0;
  std::uint32_t step_idx = 0;
  std::uint16_t count = 0;
  float max_logit = 0.0F;
  double logsumexp = 0.0;
  float tail_mass = 0.0F;
  std::array<std::uint32_t, kMaxTopK> token_ids{};
  std::array<float, kMaxTopK> logits{};

  std::uint64_t key_prompt() const noexcept {
    return prompt_hash != 0 ? prompt_hash : prompt_id;
  }
};

struct CompareResult {
  double kl = 0.0;
  double jsd = 0.0;
  bool top1_match = false;
  std::uint32_t top5_matches = 0;
  double top1 = 0.0;
  double top5 = 0.0;
};

class SnapshotWriter {
 public:
  SnapshotWriter(std::ostream& output, WriterOptions options = {});
  ~SnapshotWriter();

  SnapshotWriter(const SnapshotWriter&) = delete;
  SnapshotWriter& operator=(const SnapshotWriter&) = delete;

  bool write(const Snapshot& snapshot);
  bool finish();
  bool good() const noexcept { return good_; }
  const std::string& error() const noexcept { return error_; }
  std::uint64_t sample_count() const noexcept { return sample_count_; }
  const WriterOptions& options() const noexcept { return options_; }

 private:
  struct TocEntry {
    std::uint64_t prompt = 0;
    std::uint32_t step = 0;
    std::uint64_t offset = 0;
  };
  std::ostream* output_ = nullptr;
  WriterOptions options_{};
  std::vector<TocEntry> toc_;
  std::uint64_t offset_ = 0;
  std::uint64_t sample_count_ = 0;
  bool good_ = false;
  bool finished_ = false;
  std::string error_;

  void fail(const char* message);
};

class SnapshotReader {
 public:
  explicit SnapshotReader(std::istream& input);

  SnapshotReader(const SnapshotReader&) = delete;
  SnapshotReader& operator=(const SnapshotReader&) = delete;

  bool good() const noexcept { return good_; }
  const std::string& error() const noexcept { return error_; }
  std::size_t size() const noexcept { return toc_.size(); }
  const WriterOptions& options() const noexcept { return options_; }

  // The destination is caller-owned fixed storage. This operation does not
  // allocate, which keeps repeated random reads suitable for a hot path.
  bool read_snapshot(std::uint64_t prompt_id, std::uint32_t step_idx,
                     Snapshot& destination) const;
  bool read_at(std::size_t index, Snapshot& destination) const;

 private:
  struct TocEntry {
    std::uint64_t prompt = 0;
    std::uint32_t step = 0;
    std::uint64_t offset = 0;
  };
  struct IndexKey {
    std::uint64_t prompt = 0;
    std::uint32_t step = 0;
    bool operator==(const IndexKey& other) const noexcept {
      return prompt == other.prompt && step == other.step;
    }
  };
  struct IndexKeyHash {
    std::size_t operator()(const IndexKey& key) const noexcept {
      std::uint64_t value = key.prompt ^ (static_cast<std::uint64_t>(key.step) + 0x9E3779B97F4A7C15ULL +
                                          (key.prompt << 6U) + (key.prompt >> 2U));
      value ^= value >> 30U;
      value *= 0xBF58476D1CE4E5B9ULL;
      value ^= value >> 27U;
      value *= 0x94D049BB133111EBULL;
      value ^= value >> 31U;
      return static_cast<std::size_t>(value);
    }
  };

  std::istream* input_ = nullptr;
  WriterOptions options_{};
  std::vector<TocEntry> toc_;
  std::unordered_map<IndexKey, std::size_t, IndexKeyHash> index_;
  std::uint64_t file_size_ = 0;
  std::uint64_t records_end_ = 0;
  bool good_ = false;
  std::string error_;

  bool parse_file();
  bool read_record(std::uint64_t offset, Snapshot& destination) const;
};

CompareResult compare_snapshots(const Snapshot& reference,
                               const Snapshot& candidate) noexcept;

std::uint32_t crc32c(const void* data, std::size_t size,
                     std::uint32_t seed = 0) noexcept;

const char* value_encoding_name(ValueEncoding encoding) noexcept;

}  // namespace eval_logit_snapshot_codec
