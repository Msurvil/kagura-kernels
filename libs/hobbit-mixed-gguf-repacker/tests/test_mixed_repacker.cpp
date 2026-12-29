/* SPDX-License-Identifier: MIT */
#include "hobbit/mixed_repacker.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using hobbit::Error;
using hobbit::MixedPlan;
using hobbit::Projection;
using hobbit::Topology;

void put32(std::vector<unsigned char> &out, std::uint32_t value) {
  for (unsigned int i = 0; i < 4; ++i) out.push_back(static_cast<unsigned char>((value >> (8U * i)) & 0xffU));
}
void put64(std::vector<unsigned char> &out, std::uint64_t value) {
  for (unsigned int i = 0; i < 8; ++i) out.push_back(static_cast<unsigned char>((value >> (8U * i)) & 0xffU));
}
void put_string(std::vector<unsigned char> &out, const std::string &value) {
  put64(out, value.size());
  out.insert(out.end(), value.begin(), value.end());
}
void put_meta_u32(std::vector<unsigned char> &out, const std::string &key,
                  std::uint32_t value) {
  put_string(out, key);
  put32(out, 4); // GGUF_METADATA_VALUE_TYPE_UINT32
  put32(out, value);
}
std::uint32_t get32(const std::vector<unsigned char> &bytes, std::size_t offset) {
  return static_cast<std::uint32_t>(bytes[offset]) |
         (static_cast<std::uint32_t>(bytes[offset + 1]) << 8U) |
         (static_cast<std::uint32_t>(bytes[offset + 2]) << 16U) |
         (static_cast<std::uint32_t>(bytes[offset + 3]) << 24U);
}
std::uint64_t get64(const std::vector<unsigned char> &bytes, std::size_t offset) {
  std::uint64_t value = 0;
  for (unsigned int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[offset + i]) << (8U * i);
  return value;
}

struct Fixture {
  std::filesystem::path directory;
  std::filesystem::path high;
  std::filesystem::path low;
  Topology topology;
  std::vector<MixedPlan> plan;
};

std::filesystem::path unique_directory() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  auto path = std::filesystem::temp_directory_path() / ("hobbit-mixed-test-" + std::to_string(now));
  std::filesystem::create_directories(path);
  return path;
}

std::filesystem::path make_gguf(const std::filesystem::path &path, Topology topology,
                                std::uint32_t type, std::size_t bytes_per_tensor,
                                unsigned char seed, bool packed = false) {
  struct Tensor { std::string name; std::uint64_t offset; };
  const std::size_t count = static_cast<std::size_t>(topology.num_layers) * topology.num_experts * 3;
  std::vector<Tensor> tensors;
  tensors.reserve(count);
  std::uint64_t data_offset = 0;
  for (std::uint32_t layer = 0; layer < topology.num_layers; ++layer) {
    if (packed) {
      for (const auto &projection : {std::string("gate"), std::string("up"), std::string("down")}) {
        tensors.push_back({"blk." + std::to_string(layer) + ".ffn_" + projection + "_exps.weight",
                          data_offset});
        data_offset += static_cast<std::uint64_t>(bytes_per_tensor) * topology.num_experts;
      }
    } else {
      for (std::uint32_t expert = 0; expert < topology.num_experts; ++expert) {
        for (const auto &projection : {std::string("gate"), std::string("up"), std::string("down")}) {
          tensors.push_back({"blk." + std::to_string(layer) + ".expert." +
                                std::to_string(expert) + "." + projection + ".weight",
                            data_offset});
          data_offset += bytes_per_tensor;
        }
      }
    }
  }
  std::vector<unsigned char> header;
  put32(header, 0x46554747U);
  put32(header, 3);
  put64(header, tensors.size());
  put64(header, 5);
  put_meta_u32(header, "general.alignment", 32);
  put_meta_u32(header, "hobbit.num_layers", topology.num_layers);
  put_meta_u32(header, "hobbit.num_experts", topology.num_experts);
  put_meta_u32(header, "hobbit.hidden_dim", static_cast<std::uint32_t>(topology.hidden_dim));
  put_meta_u32(header, "hobbit.inter_dim", static_cast<std::uint32_t>(topology.inter_dim));
  for (const auto &tensor : tensors) {
    put_string(header, tensor.name);
    put32(header, 1); // one dimension
    const auto tensor_bytes = packed ? bytes_per_tensor * topology.num_experts : bytes_per_tensor;
    put64(header, type == 0 ? tensor_bytes / 4 : tensor_bytes / 2);
    put32(header, type);
    put64(header, tensor.offset);
  }
  const std::size_t aligned_header = (header.size() + 31U) & ~std::size_t(31U);
  header.resize(aligned_header, 0);
  std::vector<unsigned char> data(static_cast<std::size_t>(data_offset));
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<unsigned char>(seed + (i * 37U + i / 11U) % 251U);
  const auto checksum = hobbit::crc32c(data.data(), data.size());
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(reinterpret_cast<const char *>(header.data()), static_cast<std::streamsize>(header.size()));
  output.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
  const std::array<unsigned char, 16> footer{{'H','O','B','C','R','C','3','2',
      static_cast<unsigned char>(checksum), static_cast<unsigned char>(checksum >> 8U),
      static_cast<unsigned char>(checksum >> 16U), static_cast<unsigned char>(checksum >> 24U),
      0, 0, 0, 0}};
  output.write(reinterpret_cast<const char *>(footer.data()), static_cast<std::streamsize>(footer.size()));
  if (!output) throw std::runtime_error("fixture write failed");
  return path;
}

Fixture make_fixture(std::uint32_t layers = 2, std::uint32_t experts = 3,
                     std::size_t bytes_per_tensor = 16, bool packed = false) {
  Fixture fixture;
  fixture.directory = unique_directory();
  fixture.high = fixture.directory / "core.gguf";
  fixture.low = fixture.directory / "tier.gguf";
  fixture.topology = {layers, experts, 8, 4};
  make_gguf(fixture.high, fixture.topology, 0, bytes_per_tensor, 0x11, packed);
  make_gguf(fixture.low, fixture.topology, 1, bytes_per_tensor, 0xa1, packed);
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    fixture.plan.push_back({layer, 1, experts - 1, {layer % experts}});
  }
  return fixture;
}

void remove_fixture(const Fixture &fixture) {
  std::error_code error;
  std::filesystem::remove_all(fixture.directory, error);
}

void expect_failure(const std::function<void()> &function) {
  bool failed = false;
  try { function(); } catch (const Error &) { failed = true; }
  if (!failed) throw std::runtime_error("expected hobbit::Error");
}

void test_dryrun() {
  const auto fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(fixture.high, 64);
  const auto low = hobbit::GgufFile::open(fixture.low, 64);
  const auto stats = hobbit::dry_run(high, low, fixture.plan);
  assert(stats.raw_payload_bytes == 2U * 3U * 3U * 16U);
  assert(stats.high_precision_bytes == 2U * 3U * 16U);
  assert(stats.low_precision_bytes == 2U * 2U * 3U * 16U);
  assert(stats.output_bytes % 4096U == 0);
  assert(stats.alignment_padding_bytes == stats.output_bytes - 4096U -
             2U * 3U * 3U * 64U - stats.raw_payload_bytes);
  assert(stats.read_amplification >= 1.0);
  remove_fixture(fixture);
}

void test_manifest() {
  const auto fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  const auto output = fixture.directory / "model.vmanifest";
  hobbit::write_virtual_manifest(output, high, low, fixture.plan);
  hobbit::verify_virtual_manifest(output);
  const auto bytes = std::filesystem::file_size(output);
  assert(bytes == 64U + 2U * 3U * 3U * 64U);
  remove_fixture(fixture);
}

void test_hybrid() {
  const auto fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  const auto output = fixture.directory / "model.hpack";
  hobbit::write_hybrid_pack(output, high, low, fixture.plan, {64});
  hobbit::verify_hybrid_pack(output);
  assert(std::filesystem::file_size(output) % 4096U == 0);
  remove_fixture(fixture);
}

void test_payload() {
  const auto fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  const auto output = fixture.directory / "model.hpack";
  hobbit::write_hybrid_pack(output, high, low, fixture.plan, {128});
  std::ifstream input(output, std::ios::binary);
  input.seekg(4096);
  std::vector<unsigned char> record(64);
  input.read(reinterpret_cast<char *>(record.data()), static_cast<std::streamsize>(record.size()));
  assert(get32(record, 0) == 0 && get32(record, 1 * 4) == 0 && get32(record, 2 * 4) == 0);
  assert(get32(record, 3 * 4) == 0); // layer 0 expert 0 is hot and comes from core
  const auto output_offset = get64(record, 24);
  const auto raw_len = get64(record, 32);
  input.seekg(static_cast<std::streamoff>(output_offset));
  std::vector<unsigned char> payload(static_cast<std::size_t>(raw_len));
  input.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
  const auto expected = high.read_bytes(high.slice(0, 0, Projection::Gate).source_offset, raw_len);
  assert(std::memcmp(payload.data(), expected.data(), payload.size()) == 0);
  remove_fixture(fixture);
}

void test_corruption() {
  const auto fixture = make_fixture();
  {
    std::fstream corrupt(fixture.high, std::ios::binary | std::ios::in | std::ios::out);
    corrupt.seekp(256);
    const char value = static_cast<char>(0x7f);
    corrupt.write(&value, 1);
  }
  expect_failure([&] { (void)hobbit::GgufFile::open(fixture.high); });
  remove_fixture(fixture);

  const auto pack_fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(pack_fixture.high);
  const auto low = hobbit::GgufFile::open(pack_fixture.low);
  const auto pack = pack_fixture.directory / "corrupt.hpack";
  hobbit::write_hybrid_pack(pack, high, low, pack_fixture.plan);
  std::fstream corrupt_pack(pack, std::ios::binary | std::ios::in |
                                  std::ios::out);
  corrupt_pack.seekg(8192);
  char payload = 0;
  corrupt_pack.read(&payload, 1);
  payload = static_cast<char>(payload ^ 0x40);
  corrupt_pack.clear();
  corrupt_pack.seekp(8192);
  corrupt_pack.write(&payload, 1);
  corrupt_pack.close();
  expect_failure([&] { hobbit::verify_hybrid_pack(pack); });
  remove_fixture(pack_fixture);
}

void test_topology() {
  const auto fixture = make_fixture(3, 3);
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  Fixture mismatch = make_fixture(2, 3);
  const auto mismatch_low = hobbit::GgufFile::open(mismatch.low);
  expect_failure([&] { (void)hobbit::dry_run(high, mismatch_low, fixture.plan); });
  (void)low;
  remove_fixture(fixture);
  remove_fixture(mismatch);
}

void test_plan() {
  const auto fixture = make_fixture();
  const auto plan_path = fixture.directory / "plan.txt";
  hobbit::write_plan(plan_path, fixture.plan);
  const auto parsed = hobbit::read_plan(plan_path, fixture.topology);
  assert(parsed.size() == fixture.plan.size());
  auto duplicate = fixture.plan;
  duplicate[0].hot_expert_ids = {0, 0};
  duplicate[0].k_hi = 2;
  duplicate[0].k_lo = 1;
  expect_failure([&] { hobbit::validate_plan(fixture.topology, duplicate); });
  auto invalid = fixture.plan;
  invalid[0].hot_expert_ids = {3};
  expect_failure([&] { hobbit::validate_plan(fixture.topology, invalid); });
  auto unsorted = fixture.plan;
  unsorted[0].hot_expert_ids = {2, 0};
  unsorted[0].k_hi = 2;
  unsorted[0].k_lo = 1;
  hobbit::validate_plan(fixture.topology, unsorted);
  remove_fixture(fixture);
}

void test_alignment() {
  const auto fixture = make_fixture();
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  const auto output = fixture.directory / "model.hpack";
  hobbit::write_hybrid_pack(output, high, low, fixture.plan);
  std::ifstream input(output, std::ios::binary);
  std::vector<unsigned char> header(4096);
  input.read(reinterpret_cast<char *>(header.data()), static_cast<std::streamsize>(header.size()));
  const auto records = get64(header, 16);
  for (std::uint64_t i = 0; i < records; ++i) {
    std::vector<unsigned char> record(64);
    input.seekg(static_cast<std::streamoff>(4096 + i * 64));
    input.read(reinterpret_cast<char *>(record.data()), 64);
    if (get32(record, 8) == 0) assert(get64(record, 24) % 4096U == 0);
  }
  remove_fixture(fixture);
}

void test_bounded() {
  const auto fixture = make_fixture(3, 4, 4096);
  const auto high = hobbit::GgufFile::open(fixture.high, 32);
  const auto low = hobbit::GgufFile::open(fixture.low, 32);
  hobbit::write_hybrid_pack(fixture.directory / "bounded.hpack", high, low,
                            fixture.plan, {32});
  remove_fixture(fixture);
}

void test_packed() {
  const auto fixture = make_fixture(2, 3, 16, true);
  const auto high = hobbit::GgufFile::open(fixture.high);
  const auto low = hobbit::GgufFile::open(fixture.low);
  assert(high.slices().size() == 18);
  assert(high.slice(0, 2, Projection::Gate).raw_len == 16);
  assert(high.slice(0, 2, Projection::Gate).sub_offset ==
         high.slice(0, 0, Projection::Gate).sub_offset + 32);
  const auto output = fixture.directory / "packed.hpack";
  hobbit::write_hybrid_pack(output, high, low, fixture.plan, {64});
  hobbit::verify_hybrid_pack(output);
  remove_fixture(fixture);
}

void test_roundtrip() {
  test_dryrun();
  test_manifest();
  test_hybrid();
  test_payload();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string test = argc > 1 ? argv[1] : "roundtrip";
    if (test == "roundtrip") test_roundtrip();
    else if (test == "dryrun") test_dryrun();
    else if (test == "manifest") test_manifest();
    else if (test == "hybrid") test_hybrid();
    else if (test == "payload") test_payload();
    else if (test == "corruption") test_corruption();
    else if (test == "topology") test_topology();
    else if (test == "plan") test_plan();
    else if (test == "alignment") test_alignment();
    else if (test == "bounded") test_bounded();
    else if (test == "packed") test_packed();
    else throw std::runtime_error("unknown test");
    std::cout << "PASS " << test << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
