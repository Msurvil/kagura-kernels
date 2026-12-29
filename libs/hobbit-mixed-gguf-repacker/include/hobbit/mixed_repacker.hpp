/*
 * hobbit-mixed-gguf-repacker
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace hobbit {

class Error : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

enum class Projection : std::uint32_t { Gate = 0, Up = 1, Down = 2 };

struct Topology {
  std::uint32_t num_layers = 0;
  std::uint32_t num_experts = 0;
  std::uint64_t hidden_dim = 0;
  std::uint64_t inter_dim = 0;
  friend bool operator==(const Topology &, const Topology &) = default;
};

struct MixedPlan {
  std::uint32_t layer = 0;
  std::uint32_t k_hi = 0;
  std::uint32_t k_lo = 0;
  std::vector<std::uint32_t> hot_expert_ids;
};

struct TensorSlice {
  std::uint32_t layer = 0;
  std::uint32_t expert = 0;
  Projection projection = Projection::Gate;
  std::uint8_t source_file_id = 0;
  std::uint32_t ggml_type = 0;
  std::uint64_t source_offset = 0;
  std::uint64_t aligned_offset = 0;
  std::uint64_t aligned_len = 0;
  std::uint64_t sub_offset = 0;
  std::uint64_t raw_len = 0;
  std::uint32_t source_crc32c = 0;
};

struct GgufTensor {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  std::uint32_t ggml_type = 0;
  std::uint64_t offset = 0;
  std::uint64_t byte_length = 0;
};

class GgufFile {
public:
  static GgufFile open(const std::filesystem::path &path,
                       std::size_t io_buffer_bytes = 4U * 1024U * 1024U);

  const std::filesystem::path &path() const noexcept { return path_; }
  const Topology &topology() const noexcept { return topology_; }
  std::uint64_t data_start() const noexcept { return data_start_; }
  std::uint64_t data_end() const noexcept { return data_end_; }
  std::uint64_t file_size() const noexcept { return file_size_; }
  std::uint32_t alignment() const noexcept { return alignment_; }
  bool has_expected_crc32c() const noexcept { return expected_crc32c_ != 0; }
  std::uint32_t expected_crc32c() const noexcept { return expected_crc32c_; }
  std::uint32_t data_crc32c() const noexcept { return data_crc32c_; }
  const std::vector<GgufTensor> &tensors() const noexcept { return tensors_; }
  const std::vector<TensorSlice> &slices() const noexcept { return slices_; }

  const TensorSlice &slice(std::uint32_t layer, std::uint32_t expert,
                           Projection projection) const;
  void validate_crc32c() const;
  std::vector<std::byte> read_bytes(std::uint64_t offset,
                                    std::uint64_t length) const;

private:
  std::filesystem::path path_;
  Topology topology_{};
  std::uint64_t file_size_ = 0;
  std::uint64_t data_start_ = 0;
  std::uint64_t data_end_ = 0;
  std::uint32_t alignment_ = 32;
  std::uint32_t expected_crc32c_ = 0;
  std::uint32_t data_crc32c_ = 0;
  std::size_t io_buffer_bytes_ = 4U * 1024U * 1024U;
  std::vector<GgufTensor> tensors_;
  std::vector<TensorSlice> slices_;

  friend struct RepackLayout;
};

struct DryRunStats {
  std::uint64_t output_bytes = 0;
  std::uint64_t manifest_bytes = 0;
  std::uint64_t raw_payload_bytes = 0;
  std::uint64_t high_precision_bytes = 0;
  std::uint64_t low_precision_bytes = 0;
  std::uint64_t source_bytes_read = 0;
  std::uint64_t alignment_padding_bytes = 0;
  double read_amplification = 0.0;
};

struct RepackOptions {
  std::size_t copy_buffer_bytes = 4U * 1024U * 1024U;
};

std::uint32_t crc32c(const void *data, std::size_t size,
                    std::uint32_t initial = 0);
std::uint32_t crc32c_update(std::uint32_t state, const void *data,
                           std::size_t size);

void validate_plan(const Topology &topology, const std::vector<MixedPlan> &plan);
DryRunStats dry_run(const GgufFile &high, const GgufFile &low,
                    const std::vector<MixedPlan> &plan);

void write_virtual_manifest(const std::filesystem::path &output,
                            const GgufFile &high, const GgufFile &low,
                            const std::vector<MixedPlan> &plan,
                            const RepackOptions &options = {});

void write_hybrid_pack(const std::filesystem::path &output,
                       const GgufFile &high, const GgufFile &low,
                       const std::vector<MixedPlan> &plan,
                       const RepackOptions &options = {});

void verify_virtual_manifest(const std::filesystem::path &manifest);
void verify_hybrid_pack(const std::filesystem::path &pack);

std::vector<MixedPlan> read_plan(const std::filesystem::path &path,
                                 const Topology &topology);
void write_plan(const std::filesystem::path &path,
                const std::vector<MixedPlan> &plan);

} // namespace hobbit
