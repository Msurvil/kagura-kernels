#include "eval_logit_snapshot_codec/snapshot_codec.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>

namespace eval_logit_snapshot_codec {
namespace {

constexpr std::size_t kHeaderSize = 16;
constexpr std::size_t kRecordPrefixSize = 8;
constexpr std::size_t kFooterSize = 24;
constexpr std::uint32_t kMaxPayloadSize = 4096;
constexpr std::uint32_t kMaxTocEntries = 100000000U;

void put_u16(std::uint8_t* out, std::uint16_t value) {
  out[0] = static_cast<std::uint8_t>(value);
  out[1] = static_cast<std::uint8_t>(value >> 8);
}
void put_u32(std::uint8_t* out, std::uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) out[i] = static_cast<std::uint8_t>(value >> (8U * i));
}
void put_u64(std::uint8_t* out, std::uint64_t value) {
  for (unsigned i = 0; i < 8; ++i) out[i] = static_cast<std::uint8_t>(value >> (8U * i));
}
std::uint16_t get_u16(const std::uint8_t* in) {
  return static_cast<std::uint16_t>(in[0] | (static_cast<std::uint16_t>(in[1]) << 8));
}
std::uint32_t get_u32(const std::uint8_t* in) {
  std::uint32_t value = 0;
  for (unsigned i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(in[i]) << (8U * i);
  return value;
}
std::uint64_t get_u64(const std::uint8_t* in) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(in[i]) << (8U * i);
  return value;
}

void put_f32(std::uint8_t* out, float value) { put_u32(out, std::bit_cast<std::uint32_t>(value)); }
void put_f64(std::uint8_t* out, double value) { put_u64(out, std::bit_cast<std::uint64_t>(value)); }
float get_f32(const std::uint8_t* in) { return std::bit_cast<float>(get_u32(in)); }
double get_f64(const std::uint8_t* in) { return std::bit_cast<double>(get_u64(in)); }

std::size_t put_varint(std::uint8_t* out, std::uint32_t value) {
  std::size_t n = 0;
  while (value >= 0x80U) {
    out[n++] = static_cast<std::uint8_t>(value) | 0x80U;
    value >>= 7U;
  }
  out[n++] = static_cast<std::uint8_t>(value);
  return n;
}

bool get_varint(const std::uint8_t* data, std::size_t size, std::size_t& cursor,
                std::uint32_t& value) {
  value = 0;
  unsigned shift = 0;
  for (unsigned i = 0; i < 5; ++i) {
    if (cursor >= size) return false;
    const std::uint8_t byte = data[cursor++];
    if (i == 4 && (byte & 0xF0U) != 0) return false;
    value |= static_cast<std::uint32_t>(byte & 0x7FU) << shift;
    if ((byte & 0x80U) == 0) return true;
    shift += 7;
  }
  return false;
}

std::uint16_t float_to_half(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::uint32_t exponent = (bits >> 23U) & 0xFFU;
  const std::uint32_t mantissa = bits & 0x7FFFFFU;
  if (exponent == 0xFFU) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x0200U : 0));
  }
  const int e = static_cast<int>(exponent) - 127 + 15;
  if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (e <= 0) {
    if (e < -10) return static_cast<std::uint16_t>(sign);
    std::uint32_t m = mantissa | 0x800000U;
    const unsigned shift = static_cast<unsigned>(14 - e);
    std::uint32_t rounded = m >> shift;
    const std::uint32_t remainder = m & ((1U << shift) - 1U);
    const std::uint32_t halfway = 1U << (shift - 1U);
    if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) ++rounded;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  std::uint32_t rounded_m = mantissa >> 13U;
  const std::uint32_t remainder = mantissa & 0x1FFFU;
  if (remainder > 0x1000U || (remainder == 0x1000U && (rounded_m & 1U) != 0)) {
    ++rounded_m;
    if (rounded_m == 0x400U) return static_cast<std::uint16_t>(sign | ((e + 1) << 10));
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10U) | rounded_m);
}

float half_to_float(std::uint16_t value) {
  const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
  int exponent = static_cast<int>((value >> 10U) & 0x1FU);
  std::uint32_t mantissa = value & 0x3FFU;
  std::uint32_t bits = sign;
  if (exponent == 0) {
    if (mantissa != 0) {
      exponent = 1;
      while ((mantissa & 0x400U) == 0) {
        mantissa <<= 1U;
        --exponent;
      }
      mantissa &= 0x3FFU;
      bits |= static_cast<std::uint32_t>(exponent + 112) << 23U;
      bits |= mantissa << 13U;
    }
  } else if (exponent == 0x1FU) {
    bits |= 0x7F800000U | (mantissa << 13U);
  } else {
    bits |= static_cast<std::uint32_t>(exponent + 112) << 23U | (mantissa << 13U);
  }
  return std::bit_cast<float>(bits);
}

bool valid_encoding(std::uint8_t value) {
  return value <= static_cast<std::uint8_t>(ValueEncoding::DeltaFixed16);
}

std::uint32_t crc_bytes(const std::uint8_t* data, std::size_t size, std::uint32_t seed = 0) {
  return crc32c(data, size, seed);
}

bool write_all(std::ostream& output, const std::uint8_t* data, std::size_t size) {
  output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
  return static_cast<bool>(output);
}

std::size_t top_tokens(const Snapshot& snapshot, std::array<std::uint32_t, 5>& result) noexcept {
  std::array<bool, kMaxTopK> used{};
  const std::size_t wanted = std::min<std::size_t>(5, snapshot.count);
  for (std::size_t rank = 0; rank < wanted; ++rank) {
    std::size_t best = snapshot.count;
    for (std::size_t i = 0; i < snapshot.count; ++i) {
      if (used[i]) continue;
      if (best == snapshot.count || snapshot.logits[i] > snapshot.logits[best] ||
          (snapshot.logits[i] == snapshot.logits[best] && snapshot.token_ids[i] < snapshot.token_ids[best])) best = i;
    }
    if (best == snapshot.count) break;
    used[best] = true;
    result[rank] = snapshot.token_ids[best];
  }
  return wanted;
}

}  // namespace

std::uint32_t crc32c(const void* data, std::size_t size, std::uint32_t seed) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~seed;
  for (std::size_t i = 0; i < size; ++i) {
    crc ^= bytes[i];
    for (unsigned bit = 0; bit < 8; ++bit) {
      const std::uint32_t mask = static_cast<std::uint32_t>(-(static_cast<std::int32_t>(crc & 1U)));
      crc = (crc >> 1U) ^ (0x82F63B78U & mask);
    }
  }
  return ~crc;
}

const char* value_encoding_name(ValueEncoding encoding) noexcept {
  switch (encoding) {
    case ValueEncoding::FP32: return "FP32";
    case ValueEncoding::FP16: return "FP16";
    case ValueEncoding::DeltaFixed16: return "delta-fixed16";
  }
  return "unknown";
}

SnapshotWriter::SnapshotWriter(std::ostream& output, WriterOptions options)
    : output_(&output), options_(options), good_(true) {
  if (options_.top_k < kMinTopK || options_.top_k > kMaxTopK) {
    fail("top_k must be between 16 and 256");
    return;
  }
  const auto encoding = static_cast<std::uint8_t>(options_.value_encoding);
  if (!valid_encoding(encoding)) {
    fail("invalid value encoding");
    return;
  }
  std::uint8_t header[kHeaderSize]{};
  std::memcpy(header, "LSN1", 4);
  header[4] = static_cast<std::uint8_t>(kFormatVersion);
  header[5] = encoding;
  header[6] = static_cast<std::uint8_t>(options_.logsumexp_encoding);
  put_u16(header + 8, options_.top_k);
  put_u32(header + 12, static_cast<std::uint32_t>(kHeaderSize));
  if (!write_all(*output_, header, sizeof(header))) {
    fail("unable to write header");
    return;
  }
  offset_ = kHeaderSize;
}

SnapshotWriter::~SnapshotWriter() {
  if (good_ && !finished_) finish();
}

void SnapshotWriter::fail(const char* message) {
  good_ = false;
  if (error_.empty()) error_ = message;
}

bool SnapshotWriter::write(const Snapshot& snapshot) {
  if (!good_ || finished_) return false;
  if (snapshot.count < kMinTopK || snapshot.count > options_.top_k || snapshot.count > kMaxTopK) {
    fail("snapshot count is outside the configured Top-K");
    return false;
  }
  for (std::size_t i = 1; i < snapshot.count; ++i) {
    if (snapshot.token_ids[i - 1] >= snapshot.token_ids[i]) {
      fail("token ids must be strictly increasing");
      return false;
    }
  }
  if (!std::isfinite(snapshot.max_logit) || !std::isfinite(snapshot.logsumexp) ||
      !std::isfinite(snapshot.tail_mass) || snapshot.tail_mass < 0.0F || snapshot.tail_mass > 1.0F) {
    fail("snapshot metadata is not finite or is outside its bounds");
    return false;
  }
  for (std::size_t i = 0; i < snapshot.count; ++i) {
    if (!std::isfinite(snapshot.logits[i])) {
      fail("snapshot logits must be finite");
      return false;
    }
    if (options_.value_encoding == ValueEncoding::DeltaFixed16 && snapshot.logits[i] > snapshot.max_logit) {
      fail("delta-fixed16 logits must not exceed max_logit");
      return false;
    }
  }
  const std::uint64_t prompt = snapshot.key_prompt();
  std::uint8_t payload[kMaxPayloadSize]{};
  std::size_t cursor = 0;
  auto append = [&](const std::uint8_t* data, std::size_t size) -> bool {
    if (size > sizeof(payload) - cursor) return false;
    std::memcpy(payload + cursor, data, size);
    cursor += size;
    return true;
  };
  std::uint8_t temp[8]{};
  put_u64(temp, prompt);
  if (!append(temp, 8)) { fail("record exceeds payload limit"); return false; }
  put_u32(temp, snapshot.step_idx);
  if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
  put_u16(temp, snapshot.count);
  if (!append(temp, 2)) { fail("record exceeds payload limit"); return false; }
  put_u16(temp, 0);
  if (!append(temp, 2)) { fail("record exceeds payload limit"); return false; }
  put_f32(temp, snapshot.max_logit);
  if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
  float scale = 1.0F;
  if (options_.value_encoding == ValueEncoding::DeltaFixed16) {
    float max_delta = 0.0F;
    for (std::size_t i = 0; i < snapshot.count; ++i)
      max_delta = std::max(max_delta, std::fabs(snapshot.max_logit - snapshot.logits[i]));
    scale = std::max(max_delta / 32767.0F, 1.0e-7F);
  }
  put_f32(temp, scale);
  if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
  if (options_.logsumexp_encoding == LogsumexpEncoding::FP64) {
    put_f64(temp, snapshot.logsumexp);
    if (!append(temp, 8)) { fail("record exceeds payload limit"); return false; }
  } else {
    put_f32(temp, static_cast<float>(snapshot.logsumexp));
    if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
  }
  put_f32(temp, snapshot.tail_mass);
  if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
  std::uint32_t previous = 0;
  for (std::size_t i = 0; i < snapshot.count; ++i) {
    std::uint8_t encoded[5];
    const std::size_t n = put_varint(encoded, snapshot.token_ids[i] - previous);
    if (!append(encoded, n)) { fail("record exceeds payload limit"); return false; }
    previous = snapshot.token_ids[i];
  }
  for (std::size_t i = 0; i < snapshot.count; ++i) {
    if (options_.value_encoding == ValueEncoding::FP32) {
      put_f32(temp, snapshot.logits[i]);
      if (!append(temp, 4)) { fail("record exceeds payload limit"); return false; }
    } else if (options_.value_encoding == ValueEncoding::FP16) {
      put_u16(temp, float_to_half(snapshot.logits[i]));
      if (!append(temp, 2)) { fail("record exceeds payload limit"); return false; }
    } else {
      const float delta = (snapshot.max_logit - snapshot.logits[i]) / scale;
      const auto quantized = static_cast<std::int32_t>(std::floor(delta + 0.5F));
      if (quantized < 0 || quantized > 32767) { fail("delta-fixed16 value is out of range"); return false; }
      put_u16(temp, static_cast<std::uint16_t>(quantized));
      if (!append(temp, 2)) { fail("record exceeds payload limit"); return false; }
    }
  }
  std::uint8_t prefix[kRecordPrefixSize]{};
  std::memcpy(prefix, "REC1", 4);
  put_u32(prefix + 4, static_cast<std::uint32_t>(cursor));
  const std::uint32_t crc = crc_bytes(payload, cursor, crc_bytes(prefix, sizeof(prefix)));
  std::uint8_t crc_bytes_out[4];
  put_u32(crc_bytes_out, crc);
  if (!write_all(*output_, prefix, sizeof(prefix)) || !write_all(*output_, payload, cursor) ||
      !write_all(*output_, crc_bytes_out, sizeof(crc_bytes_out))) {
    fail("unable to write record");
    return false;
  }
  toc_.push_back({prompt, snapshot.step_idx, offset_});
  offset_ += sizeof(prefix) + cursor + sizeof(crc_bytes_out);
  ++sample_count_;
  return true;
}

bool SnapshotWriter::finish() {
  if (finished_) return good_;
  if (!good_) return false;
  std::sort(toc_.begin(), toc_.end(), [](const TocEntry& a, const TocEntry& b) {
    return std::pair{a.prompt, a.step} < std::pair{b.prompt, b.step};
  });
  for (std::size_t i = 1; i < toc_.size(); ++i) {
    if (toc_[i - 1].prompt == toc_[i].prompt && toc_[i - 1].step == toc_[i].step) {
      fail("duplicate prompt and step key");
      return false;
    }
  }
  std::uint8_t toc_header[12]{};
  std::memcpy(toc_header, "TOC1", 4);
  put_u64(toc_header + 4, static_cast<std::uint64_t>(toc_.size()));
  std::uint8_t entry[20];
  std::vector<std::uint8_t> toc_data;
  toc_data.resize(sizeof(toc_header) + toc_.size() * sizeof(entry));
  std::memcpy(toc_data.data(), toc_header, sizeof(toc_header));
  std::size_t cursor = sizeof(toc_header);
  for (const TocEntry& item : toc_) {
    put_u64(entry, item.prompt);
    put_u32(entry + 8, item.step);
    put_u64(entry + 12, item.offset);
    std::memcpy(toc_data.data() + cursor, entry, sizeof(entry));
    cursor += sizeof(entry);
  }
  const std::uint32_t toc_crc = crc_bytes(toc_data.data(), toc_data.size());
  std::uint8_t crc_out[4];
  put_u32(crc_out, toc_crc);
  const std::uint64_t toc_offset = offset_;
  if (!write_all(*output_, toc_data.data(), toc_data.size()) || !write_all(*output_, crc_out, 4)) {
    fail("unable to write TOC");
    return false;
  }
  const std::uint64_t toc_size = toc_data.size() + 4;
  std::uint8_t footer[kFooterSize]{};
  std::memcpy(footer, "END1", 4);
  put_u64(footer + 4, toc_offset);
  put_u64(footer + 12, toc_size);
  put_u32(footer + 20, crc_bytes(footer, 20));
  if (!write_all(*output_, footer, sizeof(footer))) {
    fail("unable to write footer");
    return false;
  }
  offset_ += toc_size + sizeof(footer);
  output_->flush();
  if (!*output_) { fail("unable to flush output"); return false; }
  finished_ = true;
  return true;
}

SnapshotReader::SnapshotReader(std::istream& input) : input_(&input) { good_ = parse_file(); }

bool SnapshotReader::parse_file() {
  input_->clear();
  input_->seekg(0, std::ios::end);
  const std::streamoff end = input_->tellg();
  if (end < 0 || static_cast<std::uint64_t>(end) < kHeaderSize + kFooterSize) {
    error_ = "file is truncated";
    return false;
  }
  file_size_ = static_cast<std::uint64_t>(end);
  std::uint8_t footer[kFooterSize];
  input_->seekg(end - static_cast<std::streamoff>(sizeof(footer)), std::ios::beg);
  input_->read(reinterpret_cast<char*>(footer), sizeof(footer));
  if (!*input_ || std::memcmp(footer, "END1", 4) != 0 || get_u32(footer + 20) != crc_bytes(footer, 20)) {
    error_ = "invalid footer CRC or marker";
    return false;
  }
  const std::uint64_t toc_offset = get_u64(footer + 4);
  const std::uint64_t toc_size = get_u64(footer + 12);
  if (toc_offset < kHeaderSize || toc_size < 16 || toc_offset > file_size_ - kFooterSize ||
      toc_size > file_size_ - kFooterSize - toc_offset) {
    error_ = "TOC bounds are invalid";
    return false;
  }
  std::uint8_t header[kHeaderSize];
  input_->seekg(0, std::ios::beg);
  input_->read(reinterpret_cast<char*>(header), sizeof(header));
  if (!*input_ || std::memcmp(header, "LSN1", 4) != 0 || header[4] != kFormatVersion ||
      !valid_encoding(header[5]) || header[6] > static_cast<std::uint8_t>(LogsumexpEncoding::FP64) ||
      get_u16(header + 8) < kMinTopK || get_u16(header + 8) > kMaxTopK || get_u32(header + 12) != kHeaderSize) {
    error_ = "invalid LSN1 header";
    return false;
  }
  options_.top_k = get_u16(header + 8);
  options_.value_encoding = static_cast<ValueEncoding>(header[5]);
  options_.logsumexp_encoding = static_cast<LogsumexpEncoding>(header[6]);
  if (toc_size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    error_ = "TOC is too large";
    return false;
  }
  records_end_ = toc_offset;
  const std::size_t toc_bytes_without_crc = static_cast<std::size_t>(toc_size - 4);
  if (toc_bytes_without_crc < 12) { error_ = "TOC is truncated"; return false; }
  std::vector<std::uint8_t> data(toc_bytes_without_crc);
  input_->seekg(static_cast<std::streamoff>(toc_offset), std::ios::beg);
  input_->read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
  std::uint8_t stored_crc_bytes[4];
  input_->read(reinterpret_cast<char*>(stored_crc_bytes), 4);
  if (!*input_ || get_u32(stored_crc_bytes) != crc_bytes(data.data(), data.size()) ||
      std::memcmp(data.data(), "TOC1", 4) != 0) {
    error_ = "invalid TOC CRC or marker";
    return false;
  }
  const std::uint64_t count = get_u64(data.data() + 4);
  if (count > kMaxTocEntries || data.size() != 12U + count * 20U) {
    error_ = "invalid TOC entry count";
    return false;
  }
  toc_.reserve(static_cast<std::size_t>(count));
  index_.reserve(static_cast<std::size_t>(count));
  std::size_t cursor = 12;
  for (std::uint64_t i = 0; i < count; ++i) {
    TocEntry item{get_u64(data.data() + cursor), get_u32(data.data() + cursor + 8),
                  get_u64(data.data() + cursor + 12)};
    cursor += 20;
    if (item.offset < kHeaderSize || item.offset >= toc_offset ||
        (i != 0 && std::pair{toc_[i - 1].prompt, toc_[i - 1].step} >= std::pair{item.prompt, item.step})) {
      error_ = "invalid or unsorted TOC entry";
      toc_.clear();
      return false;
    }
    toc_.push_back(item);
    if (!index_.emplace(IndexKey{item.prompt, item.step}, toc_.size() - 1).second) {
      error_ = "duplicate TOC key";
      toc_.clear();
      index_.clear();
      return false;
    }
  }
  // Validate every record while opening the file. The fixed-size scratch
  // buffer keeps this integrity pass independent of record count and avoids
  // allocations on the subsequent read hot path.
  std::array<std::uint8_t, kMaxPayloadSize> payload{};
  std::uint8_t prefix[kRecordPrefixSize];
  std::uint8_t stored_crc[4];
  std::uint64_t record_offset = kHeaderSize;
  std::size_t record_count = 0;
  while (record_offset < toc_offset) {
    if (toc_offset - record_offset < kRecordPrefixSize + 4) {
      error_ = "truncated record prefix";
      return false;
    }
    input_->clear();
    input_->seekg(static_cast<std::streamoff>(record_offset), std::ios::beg);
    input_->read(reinterpret_cast<char*>(prefix), sizeof(prefix));
    if (!*input_ || std::memcmp(prefix, "REC1", 4) != 0) {
      error_ = "invalid record marker";
      return false;
    }
    const std::uint32_t payload_size = get_u32(prefix + 4);
    if (payload_size > kMaxPayloadSize ||
        static_cast<std::uint64_t>(kRecordPrefixSize) + payload_size + 4 > toc_offset - record_offset) {
      error_ = "record bounds are invalid";
      return false;
    }
    input_->read(reinterpret_cast<char*>(payload.data()), payload_size);
    input_->read(reinterpret_cast<char*>(stored_crc), sizeof(stored_crc));
    if (!*input_ || get_u32(stored_crc) != crc32c(payload.data(), payload_size, crc32c(prefix, sizeof(prefix)))) {
      error_ = "record CRC mismatch";
      return false;
    }
    record_offset += kRecordPrefixSize + payload_size + 4;
    ++record_count;
  }
  if (record_offset != toc_offset || record_count != toc_.size()) {
    error_ = "record and TOC counts differ";
    return false;
  }
  // A TOC entry must name the same key embedded in its record. This catches
  // an index that was modified to point at a different valid record.
  for (const TocEntry& item : toc_) {
    input_->clear();
    input_->seekg(static_cast<std::streamoff>(item.offset), std::ios::beg);
    input_->read(reinterpret_cast<char*>(prefix), sizeof(prefix));
    if (!*input_ || std::memcmp(prefix, "REC1", 4) != 0) {
      error_ = "TOC points outside a record";
      return false;
    }
    const std::uint32_t payload_size = get_u32(prefix + 4);
    if (payload_size < 12 || payload_size > kMaxPayloadSize ||
        static_cast<std::uint64_t>(kRecordPrefixSize) + payload_size + 4 > toc_offset - item.offset) {
      error_ = "TOC record bounds are invalid";
      return false;
    }
    input_->read(reinterpret_cast<char*>(payload.data()), payload_size);
    input_->read(reinterpret_cast<char*>(stored_crc), sizeof(stored_crc));
    if (!*input_ || get_u32(stored_crc) != crc32c(payload.data(), payload_size, crc32c(prefix, sizeof(prefix)))) {
      error_ = "TOC record CRC mismatch";
      return false;
    }
    if (get_u64(payload.data()) != item.prompt || get_u32(payload.data() + 8) != item.step) {
      error_ = "TOC key does not match record key";
      return false;
    }
  }
  return true;
}

bool SnapshotReader::read_snapshot(std::uint64_t prompt_id, std::uint32_t step_idx,
                                   Snapshot& destination) const {
  if (!good_) return false;
  const auto found = index_.find(IndexKey{prompt_id, step_idx});
  if (found == index_.end()) return false;
  return read_record(toc_[found->second].offset, destination);
}

bool SnapshotReader::read_at(std::size_t index, Snapshot& destination) const {
  if (!good_ || index >= toc_.size()) return false;
  return read_record(toc_[index].offset, destination);
}

bool SnapshotReader::read_record(std::uint64_t offset, Snapshot& destination) const {
  if (offset + kRecordPrefixSize + 4 > records_end_) return false;
  std::uint8_t prefix[kRecordPrefixSize];
  input_->clear();
  input_->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  input_->read(reinterpret_cast<char*>(prefix), sizeof(prefix));
  if (!*input_ || std::memcmp(prefix, "REC1", 4) != 0) return false;
  const std::uint32_t payload_size = get_u32(prefix + 4);
  if (payload_size > kMaxPayloadSize || offset + kRecordPrefixSize + payload_size + 4 > records_end_) return false;
  std::array<std::uint8_t, kMaxPayloadSize> payload{};
  input_->read(reinterpret_cast<char*>(payload.data()), payload_size);
  std::uint8_t crc_data[4];
  input_->read(reinterpret_cast<char*>(crc_data), 4);
  if (!*input_ || crc32c(payload.data(), payload_size, crc32c(prefix, sizeof(prefix))) != get_u32(crc_data)) return false;
  std::size_t cursor = 0;
  const std::size_t lse_size = options_.logsumexp_encoding == LogsumexpEncoding::FP64 ? 8 : 4;
  const std::size_t fixed_size = 8 + 4 + 2 + 2 + 4 + 4 + lse_size + 4;
  if (payload_size < fixed_size) return false;
  const std::uint8_t* data = payload.data();
  const std::uint64_t prompt = get_u64(data + cursor); cursor += 8;
  const std::uint32_t step = get_u32(data + cursor); cursor += 4;
  const std::uint16_t count = get_u16(data + cursor); cursor += 2;
  cursor += 2;
  const float max_logit = get_f32(data + cursor); cursor += 4;
  const float scale = get_f32(data + cursor); cursor += 4;
  const double lse = options_.logsumexp_encoding == LogsumexpEncoding::FP64 ? get_f64(data + cursor) : static_cast<double>(get_f32(data + cursor));
  cursor += lse_size;
  const float tail = get_f32(data + cursor); cursor += 4;
  if (count < kMinTopK || count > options_.top_k || count > kMaxTopK) return false;
  if (!std::isfinite(max_logit) || !std::isfinite(scale) ||
      (options_.value_encoding == ValueEncoding::DeltaFixed16 && scale <= 0.0F) ||
      !std::isfinite(lse) || !std::isfinite(tail) || tail < 0.0F || tail > 1.0F) return false;
  Snapshot parsed{};
  parsed.prompt_id = prompt;
  parsed.prompt_hash = prompt;
  parsed.step_idx = step;
  parsed.count = count;
  parsed.max_logit = max_logit;
  parsed.logsumexp = lse;
  parsed.tail_mass = tail;
  std::uint32_t previous = 0;
  for (std::size_t i = 0; i < count; ++i) {
    std::uint32_t delta = 0;
    if (!get_varint(data, payload_size, cursor, delta) || previous > std::numeric_limits<std::uint32_t>::max() - delta) return false;
    parsed.token_ids[i] = previous + delta;
    if (i > 0 && parsed.token_ids[i - 1] >= parsed.token_ids[i]) return false;
    previous = parsed.token_ids[i];
  }
  const std::size_t value_width = options_.value_encoding == ValueEncoding::FP32 ? 4 : 2;
  if (payload_size - cursor != static_cast<std::size_t>(count) * value_width) return false;
  for (std::size_t i = 0; i < count; ++i) {
    if (options_.value_encoding == ValueEncoding::FP32) {
      parsed.logits[i] = get_f32(data + cursor); cursor += 4;
    } else if (options_.value_encoding == ValueEncoding::FP16) {
      parsed.logits[i] = half_to_float(get_u16(data + cursor)); cursor += 2;
    } else {
      const std::uint16_t quantized = get_u16(data + cursor); cursor += 2;
      parsed.logits[i] = max_logit - static_cast<float>(quantized) * scale;
    }
    if (!std::isfinite(parsed.logits[i])) return false;
  }
  if (cursor != payload_size) return false;
  destination = parsed;
  return true;
}

CompareResult compare_snapshots(const Snapshot& reference, const Snapshot& candidate) noexcept {
  CompareResult result;
  std::array<std::uint32_t, 5> ref_top_tokens{};
  std::array<std::uint32_t, 5> cand_top_tokens{};
  const std::size_t ref_top = top_tokens(reference, ref_top_tokens);
  const std::size_t cand_top = top_tokens(candidate, cand_top_tokens);
  result.top1_match = ref_top != 0 && cand_top != 0 && ref_top_tokens[0] == cand_top_tokens[0];
  result.top1 = result.top1_match ? 1.0 : 0.0;
  for (std::size_t i = 0; i < ref_top; ++i)
    for (std::size_t j = 0; j < cand_top; ++j)
      if (ref_top_tokens[i] == cand_top_tokens[j]) { ++result.top5_matches; break; }
  result.top5 = static_cast<double>(result.top5_matches) / 5.0;

  std::array<std::uint32_t, kMaxTopK * 2> tokens{};
  std::size_t token_count = 0;
  for (std::size_t i = 0; i < reference.count; ++i) tokens[token_count++] = reference.token_ids[i];
  for (std::size_t i = 0; i < candidate.count; ++i) {
    bool present = false;
    for (std::size_t j = 0; j < reference.count; ++j) if (reference.token_ids[j] == candidate.token_ids[i]) { present = true; break; }
    if (!present) tokens[token_count++] = candidate.token_ids[i];
  }
  constexpr double epsilon = 1.0e-30;
  std::array<double, kMaxTopK * 2> ref_prob{};
  std::array<double, kMaxTopK * 2> cand_prob{};
  double ref_top_sum = 0.0;
  double cand_top_sum = 0.0;
  for (std::size_t i = 0; i < token_count; ++i) {
    double p = 0.0;
    double q = 0.0;
    for (std::size_t j = 0; j < reference.count; ++j) if (reference.token_ids[j] == tokens[i]) p = std::exp(static_cast<double>(reference.logits[j]) - reference.logsumexp);
    for (std::size_t j = 0; j < candidate.count; ++j) if (candidate.token_ids[j] == tokens[i]) q = std::exp(static_cast<double>(candidate.logits[j]) - candidate.logsumexp);
    ref_prob[i] = p;
    cand_prob[i] = q;
    ref_top_sum += p;
    cand_top_sum += q;
  }
  double ref_tail = std::max(0.0, static_cast<double>(reference.tail_mass));
  double cand_tail = std::max(0.0, static_cast<double>(candidate.tail_mass));
  ref_tail = std::max(ref_tail, std::max(0.0, 1.0 - ref_top_sum));
  cand_tail = std::max(cand_tail, std::max(0.0, 1.0 - cand_top_sum));
  const double ref_total = std::max(ref_top_sum + ref_tail, epsilon);
  const double cand_total = std::max(cand_top_sum + cand_tail, epsilon);
  ref_tail /= ref_total;
  cand_tail /= cand_total;
  for (std::size_t i = 0; i < token_count; ++i) {
    const double p = ref_prob[i] / ref_total;
    const double q = cand_prob[i] / cand_total;
    result.kl += p * std::log(std::max(p, epsilon) / std::max(q, epsilon));
    const double m = 0.5 * (p + q);
    result.jsd += 0.5 * p * std::log(std::max(p, epsilon) / std::max(m, epsilon));
    result.jsd += 0.5 * q * std::log(std::max(q, epsilon) / std::max(m, epsilon));
  }
  const double tail_m = 0.5 * (ref_tail + cand_tail);
  result.kl += ref_tail * std::log(std::max(ref_tail, epsilon) / std::max(cand_tail, epsilon));
  result.jsd += 0.5 * ref_tail * std::log(std::max(ref_tail, epsilon) / std::max(tail_m, epsilon));
  result.jsd += 0.5 * cand_tail * std::log(std::max(cand_tail, epsilon) / std::max(tail_m, epsilon));
  if (result.kl < 0.0 && result.kl > -1.0e-12) result.kl = 0.0;
  if (result.jsd < 0.0 && result.jsd > -1.0e-12) result.jsd = 0.0;
  return result;
}

}  // namespace eval_logit_snapshot_codec
