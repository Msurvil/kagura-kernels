/*
 * hobbit-mixed-gguf-repacker
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#include "hobbit/mixed_repacker.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hobbit {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747U;
constexpr std::uint32_t kGgufVersion = 3U;
constexpr std::uint64_t kSector = 4096U;
constexpr std::uint64_t kManifestHeader = 64U;
constexpr std::uint64_t kManifestRecord = 64U;
constexpr std::uint64_t kPackHeader = 4096U;
constexpr std::uint64_t kPackRecord = 64U;
constexpr std::size_t kMaxIoBuffer = 64U * 1024U * 1024U;
constexpr char kCrcFooterMagic[8] = {'H', 'O', 'B', 'C', 'R', 'C', '3', '2'};

[[noreturn]] void fail(const std::string &message) { throw Error(message); }

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b,
                          const char *what) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) {
    fail(std::string("overflow while adding ") + what);
  }
  return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b,
                          const char *what) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
    fail(std::string("overflow while multiplying ") + what);
  }
  return a * b;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment,
                       const char *what) {
  if (alignment == 0 || (alignment & (alignment - 1U)) != 0) {
    fail(std::string("invalid alignment for ") + what);
  }
  const auto remainder = value & (alignment - 1U);
  return remainder == 0 ? value : checked_add(value, alignment - remainder, what);
}

std::uint64_t align_down(std::uint64_t value, std::uint64_t alignment) {
  return value & ~(alignment - 1U);
}

void read_exact(std::istream &in, void *destination, std::size_t size,
                const char *what) {
  if (size == 0) return;
  in.read(static_cast<char *>(destination), static_cast<std::streamsize>(size));
  if (!in || static_cast<std::size_t>(in.gcount()) != size) {
    fail(std::string("truncated input while reading ") + what);
  }
}

std::uint32_t read_u32(std::istream &in, const char *what) {
  std::array<unsigned char, 4> bytes{};
  read_exact(in, bytes.data(), bytes.size(), what);
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8U) |
         (static_cast<std::uint32_t>(bytes[2]) << 16U) |
         (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::uint64_t read_u64(std::istream &in, const char *what) {
  std::array<unsigned char, 8> bytes{};
  read_exact(in, bytes.data(), bytes.size(), what);
  std::uint64_t value = 0;
  for (unsigned int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[i]) << (8U * i);
  return value;
}

void put_u32(std::byte *out, std::uint32_t value) {
  out[0] = static_cast<std::byte>(value & 0xffU);
  out[1] = static_cast<std::byte>((value >> 8U) & 0xffU);
  out[2] = static_cast<std::byte>((value >> 16U) & 0xffU);
  out[3] = static_cast<std::byte>((value >> 24U) & 0xffU);
}

void put_u64(std::byte *out, std::uint64_t value) {
  for (unsigned int i = 0; i < 8; ++i) out[i] = static_cast<std::byte>((value >> (8U * i)) & 0xffU);
}

std::uint32_t get_u32(const std::byte *in) {
  return static_cast<std::uint32_t>(std::to_integer<unsigned char>(in[0])) |
         (static_cast<std::uint32_t>(std::to_integer<unsigned char>(in[1])) << 8U) |
         (static_cast<std::uint32_t>(std::to_integer<unsigned char>(in[2])) << 16U) |
         (static_cast<std::uint32_t>(std::to_integer<unsigned char>(in[3])) << 24U);
}

std::uint64_t get_u64(const std::byte *in) {
  std::uint64_t value = 0;
  for (unsigned int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(in[i])) << (8U * i);
  return value;
}

std::string lower_copy(std::string text) {
  for (char &character : text) {
    if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
  }
  return text;
}

bool parse_decimal(const std::string &text, std::uint32_t &value) {
  if (text.empty()) return false;
  std::uint32_t parsed = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return false;
  value = parsed;
  return true;
}

std::vector<std::string> split_name(const std::string &name) {
  std::vector<std::string> tokens;
  std::size_t start = 0;
  while (start <= name.size()) {
    const auto end = name.find('.', start);
    const auto length = end == std::string::npos ? name.size() - start : end - start;
    if (length != 0) tokens.emplace_back(name.substr(start, length));
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return tokens;
}

struct ParsedName {
  std::uint32_t layer = 0;
  std::uint32_t expert = 0;
  Projection projection = Projection::Gate;
  bool has_layer = false;
  bool has_expert = false;
};

ParsedName parse_tensor_name(const std::string &name) {
  const auto tokens = split_name(lower_copy(name));
  ParsedName parsed;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    std::uint32_t number = 0;
    if ((tokens[i] == "blk" || tokens[i] == "layer" || tokens[i] == "layers") &&
        i + 1 < tokens.size() && parse_decimal(tokens[i + 1], number)) {
      parsed.layer = number;
      parsed.has_layer = true;
    }
    if ((tokens[i] == "expert" || tokens[i] == "experts" || tokens[i] == "exp") &&
        i + 1 < tokens.size() && parse_decimal(tokens[i + 1], number)) {
      parsed.expert = number;
      parsed.has_expert = true;
    }
  }
  const auto lowered = lower_copy(name);
  if (lowered.find("gate") != std::string::npos) parsed.projection = Projection::Gate;
  else if (lowered.find("up") != std::string::npos) parsed.projection = Projection::Up;
  else if (lowered.find("down") != std::string::npos) parsed.projection = Projection::Down;
  else fail("tensor has no gate/up/down projection: " + name);
  if (!parsed.has_layer) fail("tensor has no layer index: " + name);
  return parsed;
}

struct TypeInfo {
  std::uint64_t block_elements;
  std::uint64_t block_bytes;
};

// Values follow the public ggml type numbering used by GGUF v3. Unknown types
// are accepted when their physical span is unambiguous from neighboring offsets.
bool type_info(std::uint32_t type, TypeInfo &info) {
  switch (type) {
  case 0: info = {1, 4}; return true;       // F32
  case 1: info = {1, 2}; return true;       // F16
  case 2: info = {32, 18}; return true;     // Q4_0
  case 3: info = {32, 20}; return true;     // Q4_1
  case 6: info = {32, 22}; return true;     // Q5_0
  case 7: info = {32, 24}; return true;     // Q5_1
  case 8: info = {32, 34}; return true;     // Q8_0
  case 9: info = {32, 36}; return true;     // Q8_1
  case 10: info = {256, 84}; return true;   // Q2_K
  case 11: info = {256, 110}; return true;  // Q3_K
  case 12: info = {256, 144}; return true;  // Q4_K
  case 13: info = {256, 176}; return true;  // Q5_K
  case 14: info = {256, 210}; return true;  // Q6_K
  case 16: info = {256, 66}; return true;   // IQ2_XXS
  case 17: info = {256, 74}; return true;   // IQ2_XS
  case 18: info = {256, 98}; return true;   // IQ3_XXS
  case 19: info = {256, 50}; return true;   // IQ1_S
  case 20: info = {32, 18}; return true;    // IQ4_NL
  case 21: info = {256, 110}; return true;  // IQ3_S
  case 22: info = {256, 82}; return true;   // IQ2_S
  case 24: info = {256, 56}; return true;   // IQ1_M
  default: return false;
  }
}

std::uint64_t type_bytes(std::uint32_t type, const std::vector<std::uint64_t> &dims) {
  TypeInfo info{};
  std::uint64_t elements = 1;
  for (const auto dimension : dims) elements = checked_mul(elements, dimension, "tensor dimensions");
  if (type_info(type, info)) {
    if (elements % info.block_elements != 0) return 0;
    return checked_mul(elements / info.block_elements, info.block_bytes, "tensor byte length");
  }
  return 0;
}

// GGUF metadata value types. This parser intentionally handles every standard
// scalar and recursively skips arrays, while retaining only topology fields.
enum class MetaType : std::uint32_t {
  U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6,
  Bool = 7, String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12
};

std::uint64_t metadata_scalar_u64(std::istream &in, MetaType type,
                                  const char *what) {
  switch (type) {
  case MetaType::U8: { unsigned char x{}; read_exact(in, &x, 1, what); return x; }
  case MetaType::I8: { std::int8_t x{}; read_exact(in, &x, 1, what); return static_cast<std::uint64_t>(x); }
  case MetaType::U16: return [&] { std::array<unsigned char, 2> b{}; read_exact(in, b.data(), 2, what); return static_cast<std::uint64_t>(b[0] | (b[1] << 8U)); }();
  case MetaType::I16: return static_cast<std::uint64_t>(static_cast<std::int16_t>(metadata_scalar_u64(in, MetaType::U16, what)));
  case MetaType::U32: return read_u32(in, what);
  case MetaType::I32: return static_cast<std::uint64_t>(static_cast<std::int32_t>(read_u32(in, what)));
  case MetaType::U64: return read_u64(in, what);
  case MetaType::I64: return static_cast<std::uint64_t>(static_cast<std::int64_t>(read_u64(in, what)));
  default: fail(std::string("metadata value is not an integer: ") + what);
  }
}

void skip_metadata_value(std::istream &in, MetaType type, const char *what);

std::string read_gguf_string(std::istream &in, const char *what) {
  const auto length = read_u64(in, what);
  if (length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) fail("GGUF string is too large");
  std::string value(static_cast<std::size_t>(length), '\0');
  read_exact(in, value.data(), value.size(), what);
  return value;
}

void skip_metadata_value(std::istream &in, MetaType type, const char *what) {
  switch (type) {
  case MetaType::U8: case MetaType::I8: case MetaType::Bool: { unsigned char x{}; read_exact(in, &x, 1, what); return; }
  case MetaType::U16: case MetaType::I16: { std::array<unsigned char, 2> x{}; read_exact(in, x.data(), x.size(), what); return; }
  case MetaType::U32: case MetaType::I32: case MetaType::F32: { std::array<unsigned char, 4> x{}; read_exact(in, x.data(), x.size(), what); return; }
  case MetaType::U64: case MetaType::I64: case MetaType::F64: { std::array<unsigned char, 8> x{}; read_exact(in, x.data(), x.size(), what); return; }
  case MetaType::String: (void)read_gguf_string(in, what); return;
  case MetaType::Array: {
    const auto element_type = static_cast<MetaType>(read_u32(in, "metadata array type"));
    const auto count = read_u64(in, "metadata array length");
    for (std::uint64_t i = 0; i < count; ++i) skip_metadata_value(in, element_type, what);
    return;
  }
  default: fail("unknown GGUF metadata type");
  }
}

struct HeaderFields {
  Topology topology{};
  std::uint32_t alignment = 32;
  std::uint32_t expected_crc = 0;
};

void assign_topology(const std::string &key, MetaType type, std::istream &in,
                     HeaderFields &fields) {
  const auto lowered = lower_copy(key);
  const bool integer = type == MetaType::U8 || type == MetaType::I8 ||
                       type == MetaType::U16 || type == MetaType::I16 ||
                       type == MetaType::U32 || type == MetaType::I32 ||
                       type == MetaType::U64 || type == MetaType::I64;
  if (!integer) {
    skip_metadata_value(in, type, "metadata value");
    return;
  }
  const auto value = metadata_scalar_u64(in, type, "metadata integer");
  if (lowered == "general.alignment" || lowered == "alignment") fields.alignment = static_cast<std::uint32_t>(value);
  else if (lowered == "hobbit.num_layers" || lowered == "num_layers" || lowered == "llama.block_count") fields.topology.num_layers = static_cast<std::uint32_t>(value);
  else if (lowered == "hobbit.num_experts" || lowered == "num_experts" || lowered == "llama.expert_count") fields.topology.num_experts = static_cast<std::uint32_t>(value);
  else if (lowered == "hobbit.hidden_dim" || lowered == "hidden_dim" || lowered == "llama.embedding_length") fields.topology.hidden_dim = value;
  else if (lowered == "hobbit.inter_dim" || lowered == "inter_dim" || lowered == "llama.feed_forward_length") fields.topology.inter_dim = value;
  else if (lowered == "hobbit.data_crc32c") fields.expected_crc = static_cast<std::uint32_t>(value);
}

std::uint64_t stream_position(std::istream &in) {
  const auto position = in.tellg();
  if (position < 0) fail("unable to determine GGUF stream position");
  return static_cast<std::uint64_t>(position);
}

std::uint64_t file_size_of(const std::filesystem::path &path) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error) fail("unable to stat input file " + path.string() + ": " + error.message());
  return size;
}

std::array<std::uint32_t, 256> make_crc_table() {
  std::array<std::uint32_t, 256> table{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t crc = i;
    for (int bit = 0; bit < 8; ++bit) crc = (crc & 1U) != 0 ? (crc >> 1U) ^ 0x82f63b78U : crc >> 1U;
    table[i] = crc;
  }
  return table;
}

const std::array<std::uint32_t, 256> &crc_table() {
  static const auto table = make_crc_table();
  return table;
}

std::uint32_t crc_stream_range(const std::filesystem::path &path,
                              std::uint64_t offset, std::uint64_t length,
                              std::size_t buffer_bytes) {
  if (buffer_bytes == 0 || buffer_bytes > kMaxIoBuffer) fail("I/O buffer size must be between 1 and 64 MiB");
  std::ifstream input(path, std::ios::binary);
  if (!input) fail("unable to open " + path.string());
  input.seekg(static_cast<std::streamoff>(offset));
  if (!input) fail("unable to seek in " + path.string());
  std::vector<std::byte> buffer(std::min<std::uint64_t>(buffer_bytes, std::max<std::uint64_t>(length, 1)));
  std::uint32_t crc = 0;
  std::uint64_t remaining = length;
  while (remaining != 0) {
    const auto amount = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffer.size()));
    read_exact(input, buffer.data(), amount, "CRC payload");
    crc = crc32c_update(crc, buffer.data(), amount);
    remaining -= amount;
  }
  return crc;
}

void check_file_range(std::uint64_t offset, std::uint64_t length,
                      std::uint64_t file_size, const char *what) {
  if (offset > file_size || length > file_size - offset) fail(std::string("out-of-range ") + what);
}

struct RepackLayout {
  struct Chosen {
    const TensorSlice *slice = nullptr;
    std::uint64_t output_offset = 0;
    std::uint32_t crc = 0;
  };
  std::vector<Chosen> entries;
  std::uint64_t data_offset = kPackHeader;
  std::uint64_t file_size = kPackHeader;
  std::uint64_t raw_bytes = 0;
  std::uint64_t padding_bytes = 0;
};

const MixedPlan &plan_for_layer(const std::vector<MixedPlan> &plan,
                                std::uint32_t layer) {
  for (const auto &row : plan) if (row.layer == layer) return row;
  fail("plan layers are not complete");
}

bool is_hot(const MixedPlan &layer_plan, std::uint32_t expert) {
  return std::find(layer_plan.hot_expert_ids.begin(), layer_plan.hot_expert_ids.end(), expert) !=
         layer_plan.hot_expert_ids.end();
}

const TensorSlice &choose_slice(const GgufFile &high, const GgufFile &low,
                                const std::vector<MixedPlan> &plan,
                                std::uint32_t layer, std::uint32_t expert,
                                Projection projection, std::uint8_t &source_id) {
  const auto &layer_plan = plan_for_layer(plan, layer);
  if (is_hot(layer_plan, expert)) {
    source_id = 0;
    return high.slice(layer, expert, projection);
  }
  source_id = 1;
  return low.slice(layer, expert, projection);
}

RepackLayout build_pack_layout(const GgufFile &high, const GgufFile &low,
                               const std::vector<MixedPlan> &plan) {
  RepackLayout layout;
  const auto count = checked_mul(static_cast<std::uint64_t>(high.topology().num_layers),
                                 checked_mul(high.topology().num_experts, 3, "record count"), "record count");
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) fail("too many hybrid records");
  layout.entries.reserve(static_cast<std::size_t>(count));
  const auto records_end = checked_add(kPackHeader, checked_mul(count, kPackRecord, "record table"), "record table");
  layout.data_offset = align_up(records_end, kSector, "pack data");
  std::uint64_t cursor = layout.data_offset;
  const auto add_expert = [&](std::uint32_t layer, std::uint32_t expert) {
    cursor = align_up(cursor, kSector, "expert data");
    for (const auto projection : {Projection::Gate, Projection::Up, Projection::Down}) {
      std::uint8_t source_id = 0;
      const auto &slice = choose_slice(high, low, plan, layer, expert, projection, source_id);
      (void)source_id;
      layout.entries.push_back({&slice, cursor, 0});
      cursor = checked_add(cursor, slice.raw_len, "expert payload");
      layout.raw_bytes = checked_add(layout.raw_bytes, slice.raw_len, "raw payload");
    }
  };
  for (std::uint32_t layer = 0; layer < high.topology().num_layers; ++layer) {
    const auto &lp = plan_for_layer(plan, layer);
    for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) if (is_hot(lp, expert)) add_expert(layer, expert);
    for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) if (!is_hot(lp, expert)) add_expert(layer, expert);
  }
  layout.file_size = align_up(cursor, kSector, "pack file");
  layout.padding_bytes = layout.file_size - records_end - layout.raw_bytes;
  return layout;
}

std::vector<std::byte> read_file_bytes(const std::filesystem::path &path,
                                       std::uint64_t offset, std::uint64_t length) {
  if (length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) fail("requested read is too large");
  std::ifstream input(path, std::ios::binary);
  if (!input) fail("unable to open " + path.string());
  input.seekg(static_cast<std::streamoff>(offset));
  if (!input) fail("unable to seek in " + path.string());
  std::vector<std::byte> bytes(static_cast<std::size_t>(length));
  read_exact(input, bytes.data(), bytes.size(), "payload");
  return bytes;
}

void copy_range(std::ostream &output, const GgufFile &source,
                const TensorSlice &slice, std::size_t buffer_bytes,
                std::uint32_t *crc_out = nullptr) {
  if (buffer_bytes == 0) fail("copy buffer size must be nonzero");
  const auto source_offset = checked_add(slice.aligned_offset, slice.sub_offset,
                                         "tensor slice source offset");
  check_file_range(source_offset, slice.raw_len,
                   source.file_size(), "tensor slice");
  std::ifstream input(source.path(), std::ios::binary);
  if (!input) fail("unable to open " + source.path().string());
  input.seekg(static_cast<std::streamoff>(source_offset));
  if (!input) fail("unable to seek source tensor");
  std::vector<std::byte> buffer(std::min<std::uint64_t>(buffer_bytes, std::max<std::uint64_t>(slice.raw_len, 1)));
  std::uint64_t remaining = slice.raw_len;
  std::uint32_t crc = 0;
  while (remaining != 0) {
    const auto amount = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffer.size()));
    read_exact(input, buffer.data(), amount, "tensor payload");
    output.write(reinterpret_cast<const char *>(buffer.data()), static_cast<std::streamsize>(amount));
    if (!output) fail("unable to write tensor payload");
    crc = crc32c_update(crc, buffer.data(), amount);
    remaining -= amount;
  }
  if (crc_out != nullptr) *crc_out = crc;
}

void write_zeroes(std::ostream &output, std::uint64_t count,
                  std::size_t buffer_bytes) {
  if (count == 0) return;
  std::vector<std::byte> zeroes(std::min<std::uint64_t>(std::max<std::size_t>(buffer_bytes, 1), count), std::byte{0});
  while (count != 0) {
    const auto amount = static_cast<std::size_t>(std::min<std::uint64_t>(count, zeroes.size()));
    output.write(reinterpret_cast<const char *>(zeroes.data()), static_cast<std::streamsize>(amount));
    if (!output) fail("unable to write alignment padding");
    count -= amount;
  }
}

std::vector<std::byte> make_manifest_header(const Topology &topology,
                                            std::uint64_t records,
                                            std::uint32_t payload_crc) {
  std::vector<std::byte> header(kManifestHeader, std::byte{0});
  std::memcpy(header.data(), "HOBVMF01", 8);
  put_u32(header.data() + 8, 1);
  put_u32(header.data() + 12, static_cast<std::uint32_t>(kManifestHeader));
  put_u64(header.data() + 16, records);
  put_u32(header.data() + 24, topology.num_layers);
  put_u32(header.data() + 28, topology.num_experts);
  put_u64(header.data() + 32, topology.hidden_dim);
  put_u64(header.data() + 40, topology.inter_dim);
  put_u32(header.data() + 48, static_cast<std::uint32_t>(kManifestRecord));
  put_u32(header.data() + 56, payload_crc);
  put_u32(header.data() + 60, 0);
  put_u32(header.data() + 60, crc32c(header.data(), 60));
  return header;
}

std::vector<std::byte> make_manifest_record(const TensorSlice &slice,
                                            std::uint8_t source_id,
                                            std::uint32_t crc) {
  std::vector<std::byte> record(kManifestRecord, std::byte{0});
  put_u32(record.data() + 0, slice.layer);
  put_u32(record.data() + 4, slice.expert);
  put_u32(record.data() + 8, static_cast<std::uint32_t>(slice.projection));
  put_u32(record.data() + 12, source_id);
  put_u32(record.data() + 16, slice.ggml_type);
  put_u64(record.data() + 24, slice.aligned_offset);
  put_u64(record.data() + 32, slice.aligned_len);
  put_u64(record.data() + 40, slice.sub_offset);
  put_u64(record.data() + 48, slice.raw_len);
  put_u32(record.data() + 56, crc);
  return record;
}

std::vector<std::byte> make_pack_header(const Topology &topology,
                                        std::uint64_t records,
                                        std::uint64_t data_offset,
                                        std::uint64_t file_size,
                                        std::uint32_t global_crc) {
  std::vector<std::byte> header(kPackHeader, std::byte{0});
  std::memcpy(header.data(), "HOBHPK01", 8);
  put_u32(header.data() + 8, 1);
  put_u32(header.data() + 12, static_cast<std::uint32_t>(kPackHeader));
  put_u64(header.data() + 16, records);
  put_u32(header.data() + 24, topology.num_layers);
  put_u32(header.data() + 28, topology.num_experts);
  put_u64(header.data() + 32, topology.hidden_dim);
  put_u64(header.data() + 40, topology.inter_dim);
  put_u32(header.data() + 48, static_cast<std::uint32_t>(kPackRecord));
  put_u64(header.data() + 56, data_offset);
  put_u64(header.data() + 64, file_size);
  put_u32(header.data() + 72, global_crc);
  put_u32(header.data() + 76, 0);
  put_u32(header.data() + 76, crc32c(header.data(), header.size()));
  return header;
}

std::vector<std::byte> make_pack_record(const TensorSlice &slice,
                                        std::uint8_t source_id,
                                        std::uint64_t output_offset,
                                        std::uint32_t crc) {
  std::vector<std::byte> record(kPackRecord, std::byte{0});
  put_u32(record.data() + 0, slice.layer);
  put_u32(record.data() + 4, slice.expert);
  put_u32(record.data() + 8, static_cast<std::uint32_t>(slice.projection));
  put_u32(record.data() + 12, source_id);
  put_u32(record.data() + 16, slice.ggml_type);
  put_u64(record.data() + 24, output_offset);
  put_u64(record.data() + 32, slice.raw_len);
  put_u32(record.data() + 40, crc);
  put_u64(record.data() + 48, slice.aligned_offset);
  put_u64(record.data() + 56, slice.aligned_len);
  return record;
}

void write_at(std::fstream &stream, std::uint64_t offset,
              const std::vector<std::byte> &bytes) {
  stream.seekp(static_cast<std::streamoff>(offset));
  if (!stream) fail("unable to seek output");
  stream.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!stream) fail("unable to patch output");
}

std::uint64_t records_count(const Topology &topology) {
  return checked_mul(topology.num_layers, checked_mul(topology.num_experts, 3, "record count"), "record count");
}

std::uint64_t source_read_amplification_bytes(const GgufFile &high,
                                              const GgufFile &low,
                                              const std::vector<MixedPlan> &plan) {
  std::uint64_t bytes = 0;
  for (std::uint32_t layer = 0; layer < high.topology().num_layers; ++layer) {
    const auto &lp = plan_for_layer(plan, layer);
    for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) {
      const auto &source = is_hot(lp, expert) ? high : low;
      for (const auto projection : {Projection::Gate, Projection::Up, Projection::Down}) {
        const auto &slice = source.slice(layer, expert, projection);
        bytes = checked_add(bytes, slice.aligned_len, "source read bytes");
      }
    }
  }
  return bytes;
}

} // namespace

std::uint32_t crc32c_update(std::uint32_t state, const void *data,
                            std::size_t size) {
  const auto *bytes = static_cast<const unsigned char *>(data);
  const auto &table = crc_table();
  std::uint32_t crc = ~state;
  for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ bytes[i]) & 0xffU] ^ (crc >> 8U);
  return ~crc;
}

std::uint32_t crc32c(const void *data, std::size_t size,
                    std::uint32_t initial) {
  return crc32c_update(initial, data, size);
}

GgufFile GgufFile::open(const std::filesystem::path &path,
                        std::size_t io_buffer_bytes) {
  if (io_buffer_bytes == 0 || io_buffer_bytes > kMaxIoBuffer) fail("I/O buffer size must be between 1 and 64 MiB");
  GgufFile file;
  file.path_ = path;
  file.io_buffer_bytes_ = io_buffer_bytes;
  file.file_size_ = file_size_of(path);
  std::ifstream input(path, std::ios::binary);
  if (!input) fail("unable to open GGUF file " + path.string());
  if (file.file_size_ < 24) fail("GGUF file is smaller than its header");
  if (read_u32(input, "GGUF magic") != kGgufMagic) fail("invalid GGUF magic");
  if (read_u32(input, "GGUF version") != kGgufVersion) fail("only GGUF version 3 is supported");
  const auto tensor_count = read_u64(input, "GGUF tensor count");
  const auto metadata_count = read_u64(input, "GGUF metadata count");
  if (tensor_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) fail("too many GGUF tensors");
  HeaderFields fields;
  for (std::uint64_t index = 0; index < metadata_count; ++index) {
    const auto key = read_gguf_string(input, "metadata key");
    const auto type = static_cast<MetaType>(read_u32(input, "metadata type"));
    assign_topology(key, type, input, fields);
  }
  file.alignment_ = fields.alignment;
  file.topology_ = fields.topology;
  file.expected_crc32c_ = fields.expected_crc;
  if (file.alignment_ == 0 || (file.alignment_ & (file.alignment_ - 1U)) != 0) fail("GGUF alignment must be a power of two");
  file.tensors_.reserve(static_cast<std::size_t>(tensor_count));
  for (std::uint64_t index = 0; index < tensor_count; ++index) {
    GgufTensor tensor;
    tensor.name = read_gguf_string(input, "tensor name");
    const auto dimensions = read_u32(input, "tensor dimensions");
    if (dimensions > 16) fail("GGUF tensor has unreasonable dimension count");
    tensor.dimensions.reserve(dimensions);
    for (std::uint32_t dimension = 0; dimension < dimensions; ++dimension) tensor.dimensions.push_back(read_u64(input, "tensor dimension"));
    tensor.ggml_type = read_u32(input, "tensor type");
    tensor.offset = read_u64(input, "tensor offset");
    file.tensors_.push_back(std::move(tensor));
  }
  const auto header_end = stream_position(input);
  file.data_start_ = align_up(header_end, file.alignment_, "GGUF data");
  file.data_end_ = file.file_size_;
  if (file.file_size_ >= 16) {
    input.seekg(static_cast<std::streamoff>(file.file_size_ - 16));
    std::array<unsigned char, 16> footer{};
    read_exact(input, footer.data(), footer.size(), "CRC footer");
    if (std::memcmp(footer.data(), kCrcFooterMagic, 8) == 0) {
      file.data_end_ = file.file_size_ - 16;
      file.expected_crc32c_ = static_cast<std::uint32_t>(footer[8]) |
                              (static_cast<std::uint32_t>(footer[9]) << 8U) |
                              (static_cast<std::uint32_t>(footer[10]) << 16U) |
                              (static_cast<std::uint32_t>(footer[11]) << 24U);
    }
  }
  if (file.data_start_ > file.data_end_) fail("GGUF data starts beyond end of file");
  std::vector<std::uint64_t> sorted_offsets;
  sorted_offsets.reserve(file.tensors_.size());
  for (const auto &tensor : file.tensors_) {
    if (tensor.offset > file.data_end_ - file.data_start_) fail("GGUF tensor offset is outside data");
    sorted_offsets.push_back(tensor.offset);
  }
  std::sort(sorted_offsets.begin(), sorted_offsets.end());
  sorted_offsets.erase(std::unique(sorted_offsets.begin(), sorted_offsets.end()), sorted_offsets.end());
  for (auto &tensor : file.tensors_) {
    const auto next = std::upper_bound(sorted_offsets.begin(), sorted_offsets.end(), tensor.offset);
    const auto physical_end = next == sorted_offsets.end() ? file.data_end_ - file.data_start_ : *next;
    if (physical_end < tensor.offset) fail("GGUF tensor offsets are not ordered");
    const auto physical_span = physical_end - tensor.offset;
    const auto expected = type_bytes(tensor.ggml_type, tensor.dimensions);
    tensor.byte_length = expected != 0 && expected <= physical_span ? expected : physical_span;
    if (tensor.byte_length == 0) fail("GGUF tensor has zero byte length: " + tensor.name);
    if (tensor.offset > file.data_end_ - file.data_start_ || tensor.byte_length > file.data_end_ - file.data_start_ - tensor.offset) fail("GGUF tensor exceeds data region");
  }
  if (file.topology_.num_layers == 0 || file.topology_.num_experts == 0 || file.topology_.hidden_dim == 0 || file.topology_.inter_dim == 0) {
    fail("GGUF is missing hobbit topology metadata");
  }
  std::unordered_map<std::string, std::size_t> keys;
  for (std::size_t index = 0; index < file.tensors_.size(); ++index) {
    const auto &tensor = file.tensors_[index];
    const auto parsed = parse_tensor_name(tensor.name);
    if (parsed.layer >= file.topology_.num_layers) fail("tensor layer is outside topology: " + tensor.name);
    if (parsed.has_expert && parsed.expert >= file.topology_.num_experts) fail("tensor expert is outside topology: " + tensor.name);
    const auto per_expert = parsed.has_expert ? tensor.byte_length : (tensor.byte_length % file.topology_.num_experts == 0 ? tensor.byte_length / file.topology_.num_experts : 0);
    if (per_expert == 0) fail("packed expert tensor is not divisible by expert count: " + tensor.name);
    const auto first_expert = parsed.has_expert ? parsed.expert : 0U;
    const auto last_expert = parsed.has_expert ? parsed.expert + 1U : file.topology_.num_experts;
    for (std::uint32_t expert = first_expert; expert < last_expert; ++expert) {
      TensorSlice slice;
      slice.layer = parsed.layer;
      slice.expert = expert;
      slice.projection = parsed.projection;
      slice.ggml_type = tensor.ggml_type;
      slice.source_offset = checked_add(file.data_start_, tensor.offset, "tensor source offset");
      const auto local_sub = parsed.has_expert ? 0U : checked_mul(expert, per_expert, "packed expert offset");
      const auto absolute = checked_add(slice.source_offset, local_sub, "tensor slice offset");
      slice.aligned_offset = align_down(absolute, kSector);
      slice.sub_offset = absolute - slice.aligned_offset;
      slice.raw_len = per_expert;
      slice.aligned_len = align_up(checked_add(slice.sub_offset, slice.raw_len,
                                               "slice aligned length"),
                                  kSector, "slice aligned length");
      const auto key = std::to_string(slice.layer) + ":" + std::to_string(slice.expert) + ":" + std::to_string(static_cast<unsigned int>(slice.projection));
      if (!keys.emplace(key, file.slices_.size()).second) fail("duplicate layer/expert/projection tensor: " + key);
      file.slices_.push_back(slice);
    }
  }
  const auto required = checked_mul(static_cast<std::uint64_t>(file.topology_.num_layers), checked_mul(file.topology_.num_experts, 3, "topology slices"), "topology slices");
  if (file.slices_.size() != required) fail("GGUF does not contain exactly three projections for every expert");
  file.data_crc32c_ = crc_stream_range(file.path_, file.data_start_, file.data_end_ - file.data_start_, file.io_buffer_bytes_);
  if (file.expected_crc32c_ != 0 && file.data_crc32c_ != file.expected_crc32c_) fail("GGUF CRC32C mismatch: " + path.string());
  return file;
}

const TensorSlice &GgufFile::slice(std::uint32_t layer, std::uint32_t expert,
                                   Projection projection) const {
  for (const auto &candidate : slices_) if (candidate.layer == layer && candidate.expert == expert && candidate.projection == projection) return candidate;
  fail("requested tensor slice is absent");
}

void GgufFile::validate_crc32c() const {
  const auto actual = crc_stream_range(path_, data_start_, data_end_ - data_start_, io_buffer_bytes_);
  if (actual != data_crc32c_ || (expected_crc32c_ != 0 && actual != expected_crc32c_)) fail("GGUF CRC32C mismatch: " + path_.string());
}

std::vector<std::byte> GgufFile::read_bytes(std::uint64_t offset,
                                            std::uint64_t length) const {
  check_file_range(offset, length, file_size_, "file read");
  return read_file_bytes(path_, offset, length);
}

void validate_plan(const Topology &topology, const std::vector<MixedPlan> &plan) {
  if (plan.size() != topology.num_layers) fail("plan must contain one row per layer");
  std::vector<bool> seen(topology.num_layers, false);
  for (const auto &layer : plan) {
    if (layer.layer >= topology.num_layers) fail("plan layer is outside topology");
    if (seen[layer.layer]) fail("duplicate plan layer");
    seen[layer.layer] = true;
    if (layer.k_hi != layer.hot_expert_ids.size()) fail("K_hi must equal hot_expert_ids length");
    if (layer.k_hi > topology.num_experts || layer.k_lo > topology.num_experts ||
        static_cast<std::uint64_t>(layer.k_hi) + layer.k_lo != topology.num_experts) fail("K_hi + K_lo must equal num_experts");
    std::set<std::uint32_t> unique;
    for (const auto expert : layer.hot_expert_ids) {
      if (expert >= topology.num_experts) fail("hot expert id is outside topology");
      if (!unique.insert(expert).second) fail("duplicate hot expert id");
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) fail("plan has missing layer");
}

DryRunStats dry_run(const GgufFile &high, const GgufFile &low,
                    const std::vector<MixedPlan> &plan) {
  if (high.topology() != low.topology()) fail("high and low GGUF topology mismatch");
  validate_plan(high.topology(), plan);
  high.validate_crc32c();
  low.validate_crc32c();
  DryRunStats stats;
  const auto records = records_count(high.topology());
  stats.manifest_bytes = checked_add(kManifestHeader, checked_mul(records, kManifestRecord, "manifest size"), "manifest size");
  const auto layout = build_pack_layout(high, low, plan);
  stats.output_bytes = layout.file_size;
  stats.raw_payload_bytes = layout.raw_bytes;
  stats.alignment_padding_bytes = layout.padding_bytes;
  stats.source_bytes_read = source_read_amplification_bytes(high, low, plan);
  for (std::uint32_t layer = 0; layer < high.topology().num_layers; ++layer) {
    const auto &lp = plan_for_layer(plan, layer);
    for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) {
      const auto &source = is_hot(lp, expert) ? high : low;
      for (const auto projection : {Projection::Gate, Projection::Up, Projection::Down}) {
        const auto &slice = source.slice(layer, expert, projection);
        if (is_hot(lp, expert)) stats.high_precision_bytes = checked_add(stats.high_precision_bytes, slice.raw_len, "high precision footprint");
        else stats.low_precision_bytes = checked_add(stats.low_precision_bytes, slice.raw_len, "low precision footprint");
      }
    }
  }
  stats.read_amplification = stats.raw_payload_bytes == 0 ? 0.0 : static_cast<double>(stats.source_bytes_read) / static_cast<double>(stats.raw_payload_bytes);
  return stats;
}

void write_virtual_manifest(const std::filesystem::path &output,
                            const GgufFile &high, const GgufFile &low,
                            const std::vector<MixedPlan> &plan,
                            const RepackOptions &options) {
  if (options.copy_buffer_bytes == 0 || options.copy_buffer_bytes > kMaxIoBuffer) {
    fail("copy buffer size must be between 1 and 64 MiB");
  }
  if (high.topology() != low.topology()) fail("high and low GGUF topology mismatch");
  validate_plan(high.topology(), plan);
  high.validate_crc32c();
  low.validate_crc32c();
  std::fstream out(output, std::ios::binary | std::ios::in |
                           std::ios::out | std::ios::trunc);
  if (!out) fail("unable to create manifest " + output.string());
  const auto records = records_count(high.topology());
  const std::vector<std::byte> blank(kManifestHeader, std::byte{0});
  out.write(reinterpret_cast<const char *>(blank.data()),
            static_cast<std::streamsize>(blank.size()));
  if (!out) fail("unable to write manifest header");
  std::uint32_t payload_crc = 0;
  std::uint64_t written = 0;
  for (std::uint32_t layer = 0; layer < high.topology().num_layers; ++layer) {
    for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) {
      for (const auto projection : {Projection::Gate, Projection::Up,
                                    Projection::Down}) {
        std::uint8_t source_id = 0;
        const auto &slice = choose_slice(high, low, plan, layer, expert,
                                         projection, source_id);
        const auto source_offset = checked_add(slice.aligned_offset, slice.sub_offset,
                                               "manifest source offset");
        const auto &source = source_id == 0 ? high : low;
        const auto crc = crc_stream_range(source.path(), source_offset,
                                          slice.raw_len, options.copy_buffer_bytes);
        const auto record = make_manifest_record(slice, source_id, crc);
        out.write(reinterpret_cast<const char *>(record.data()),
                  static_cast<std::streamsize>(record.size()));
        if (!out) fail("unable to write manifest record");
        payload_crc = crc32c_update(payload_crc, record.data(), record.size());
        ++written;
      }
    }
  }
  if (written != records) fail("internal manifest record count mismatch");
  const auto header = make_manifest_header(high.topology(), records, payload_crc);
  write_at(out, 0, header);
  out.flush();
  if (!out) fail("unable to finalize manifest");
  out.close();
}

void write_hybrid_pack(const std::filesystem::path &output,
                       const GgufFile &high, const GgufFile &low,
                       const std::vector<MixedPlan> &plan,
                       const RepackOptions &options) {
  if (options.copy_buffer_bytes == 0 || options.copy_buffer_bytes > kMaxIoBuffer) fail("copy buffer size must be between 1 and 64 MiB");
  if (high.topology() != low.topology()) fail("high and low GGUF topology mismatch");
  validate_plan(high.topology(), plan);
  high.validate_crc32c();
  low.validate_crc32c();
  auto layout = build_pack_layout(high, low, plan);
  const auto records = records_count(high.topology());
  std::fstream stream(output, std::ios::binary | std::ios::in |
                               std::ios::out | std::ios::trunc);
  if (!stream) fail("unable to create hybrid pack " + output.string());

  std::vector<std::byte> zero_header(kPackHeader, std::byte{0});
  stream.write(reinterpret_cast<const char *>(zero_header.data()),
               static_cast<std::streamsize>(zero_header.size()));
  if (!stream) fail("unable to write pack header");
  const auto table_bytes = checked_mul(records, kPackRecord, "pack record table");
  write_zeroes(stream, table_bytes, options.copy_buffer_bytes);
  std::uint64_t position = checked_add(kPackHeader, table_bytes,
                                       "pack data position");
  write_zeroes(stream, layout.data_offset - position, options.copy_buffer_bytes);
  position = layout.data_offset;

  std::size_t index = 0;
  for (std::uint32_t layer = 0; layer < high.topology().num_layers; ++layer) {
    const auto &lp = plan_for_layer(plan, layer);
    for (int hot_pass = 0; hot_pass < 2; ++hot_pass) {
      for (std::uint32_t expert = 0; expert < high.topology().num_experts; ++expert) {
        if (is_hot(lp, expert) != (hot_pass == 0)) continue;
        const auto expert_start = align_up(position, kSector, "expert output");
        write_zeroes(stream, expert_start - position, options.copy_buffer_bytes);
        position = expert_start;
        for (const auto projection : {Projection::Gate, Projection::Up,
                                      Projection::Down}) {
          std::uint8_t source_id = 0;
          const auto &slice = choose_slice(high, low, plan, layer, expert,
                                           projection, source_id);
          const auto &source = source_id == 0 ? high : low;
          std::uint32_t crc = 0;
          if (index >= layout.entries.size() || layout.entries[index].slice != &slice) {
            fail("internal hybrid layout order mismatch");
          }
          layout.entries[index].output_offset = position;
          copy_range(stream, source, slice, options.copy_buffer_bytes, &crc);
          layout.entries[index].crc = crc;
          ++index;
          position = checked_add(position, slice.raw_len, "pack output position");
        }
      }
    }
  }
  if (index != layout.entries.size()) fail("internal hybrid record count mismatch");
  if (position > layout.file_size) fail("hybrid payload exceeded planned output size");
  write_zeroes(stream, layout.file_size - position, options.copy_buffer_bytes);
  stream.flush();
  if (!stream) fail("unable to flush hybrid pack");

  const auto global_crc = crc_stream_range(output, layout.data_offset,
                                           layout.file_size - layout.data_offset,
                                           options.copy_buffer_bytes);
  for (std::size_t i = 0; i < layout.entries.size(); ++i) {
    const auto &entry = layout.entries[i];
    const auto &lp = plan_for_layer(plan, entry.slice->layer);
    const auto source_id = is_hot(lp, entry.slice->expert) ? 0U : 1U;
    const auto record = make_pack_record(*entry.slice,
                                         static_cast<std::uint8_t>(source_id),
                                         entry.output_offset, entry.crc);
    write_at(stream, kPackHeader + static_cast<std::uint64_t>(i) * kPackRecord,
             record);
  }
  const auto header = make_pack_header(high.topology(), records, layout.data_offset,
                                       layout.file_size, global_crc);
  write_at(stream, 0, header);
  stream.flush();
  if (!stream) fail("unable to finalize hybrid pack");
  stream.close();
  verify_hybrid_pack(output);
}

void verify_virtual_manifest(const std::filesystem::path &manifest) {
  const auto size = file_size_of(manifest);
  if (size < kManifestHeader) fail("manifest is truncated");
  const auto header = read_file_bytes(manifest, 0, kManifestHeader);
  if (std::memcmp(header.data(), "HOBVMF01", 8) != 0) fail("invalid virtual manifest magic");
  if (get_u32(header.data() + 8) != 1 || get_u32(header.data() + 12) != kManifestHeader || get_u32(header.data() + 48) != kManifestRecord) fail("unsupported virtual manifest header");
  const auto records = get_u64(header.data() + 16);
  const auto payload_size = checked_mul(records, kManifestRecord, "manifest payload");
  if (checked_add(kManifestHeader, payload_size, "manifest file size") != size) fail("virtual manifest size mismatch");
  auto header_copy = header;
  put_u32(header_copy.data() + 60, 0);
  if (crc32c(header_copy.data(), header_copy.size() - 4) != get_u32(header.data() + 60)) fail("virtual manifest header CRC32C mismatch");
  if (crc_stream_range(manifest, kManifestHeader, payload_size, 4U * 1024U * 1024U) !=
      get_u32(header.data() + 56)) fail("virtual manifest payload CRC32C mismatch");
  for (std::uint64_t i = 0; i < records; ++i) {
    const auto record_bytes = read_file_bytes(manifest,
                                              kManifestHeader + i * kManifestRecord,
                                              kManifestRecord);
    const auto *record = record_bytes.data();
    const auto source = get_u32(record + 12);
    const auto aligned_len = get_u64(record + 32);
    const auto sub_offset = get_u64(record + 40);
    const auto raw_len = get_u64(record + 48);
    if (source > 1 || get_u32(record + 8) > 2 || sub_offset > aligned_len ||
        raw_len > aligned_len - sub_offset) {
      fail("invalid virtual manifest record");
    }
  }
}

void verify_hybrid_pack(const std::filesystem::path &pack) {
  const auto size = file_size_of(pack);
  if (size < kPackHeader) fail("hybrid pack is truncated");
  const auto header = read_file_bytes(pack, 0, kPackHeader);
  if (std::memcmp(header.data(), "HOBHPK01", 8) != 0) fail("invalid hybrid pack magic");
  if (get_u32(header.data() + 8) != 1 || get_u32(header.data() + 12) != kPackHeader || get_u32(header.data() + 48) != kPackRecord) fail("unsupported hybrid pack header");
  const auto records = get_u64(header.data() + 16);
  const auto data_offset = get_u64(header.data() + 56);
  const auto declared_size = get_u64(header.data() + 64);
  if (declared_size != size || data_offset < kPackHeader || data_offset > size || data_offset % kSector != 0) fail("invalid hybrid pack layout");
  auto header_copy = header;
  put_u32(header_copy.data() + 76, 0);
  if (crc32c(header_copy.data(), header_copy.size()) != get_u32(header.data() + 76)) fail("hybrid pack header CRC32C mismatch");
  const auto table_bytes = checked_mul(records, kPackRecord, "pack record table");
  if (checked_add(kPackHeader, table_bytes, "pack table") > data_offset) fail("hybrid pack record table overlaps data");
  std::uint64_t previous = data_offset;
  for (std::uint64_t i = 0; i < records; ++i) {
    const auto record_bytes = read_file_bytes(pack, kPackHeader + i * kPackRecord,
                                              kPackRecord);
    const auto *record = record_bytes.data();
    const auto output_offset = get_u64(record + 24);
    const auto length = get_u64(record + 32);
    if (get_u32(record + 8) > 2 || get_u32(record + 12) > 1 ||
        output_offset < data_offset ||
        (get_u32(record + 8) == 0 && output_offset % kSector != 0) ||
        length > size - output_offset) fail("invalid hybrid pack record");
    if (output_offset < previous) fail("hybrid pack records are not ordered");
    if (crc_stream_range(pack, output_offset, length, 4U * 1024U * 1024U) !=
        get_u32(record + 40)) fail("hybrid pack per-slice CRC32C mismatch");
    previous = output_offset + length;
  }
  const auto global = crc_stream_range(pack, data_offset, size - data_offset, 4U * 1024U * 1024U);
  if (global != get_u32(header.data() + 72)) fail("hybrid pack global CRC32C mismatch");
}

std::vector<MixedPlan> read_plan(const std::filesystem::path &path,
                                 const Topology &topology) {
  std::ifstream input(path);
  if (!input) fail("unable to open plan " + path.string());
  std::vector<MixedPlan> plan;
  std::string line;
  while (std::getline(input, line)) {
    const auto comment = line.find('#');
    if (comment != std::string::npos) line.resize(comment);
    std::istringstream probe(line);
    MixedPlan row;
    std::string first_token;
    if (!(probe >> first_token)) continue;
    std::istringstream parser(line);
    if (!(parser >> row.layer >> row.k_hi >> row.k_lo)) fail("invalid plan row");
    std::uint32_t expert = 0;
    while (parser >> expert) row.hot_expert_ids.push_back(expert);
    if (!parser.eof()) fail("invalid token in plan row");
    plan.push_back(std::move(row));
  }
  validate_plan(topology, plan);
  return plan;
}

void write_plan(const std::filesystem::path &path,
                const std::vector<MixedPlan> &plan) {
  std::ofstream output(path);
  if (!output) fail("unable to create plan " + path.string());
  for (const auto &row : plan) {
    output << row.layer << ' ' << row.k_hi << ' ' << row.k_lo;
    for (const auto expert : row.hot_expert_ids) output << ' ' << expert;
    output << '\n';
  }
  if (!output) fail("unable to write plan");
}

} // namespace hobbit
