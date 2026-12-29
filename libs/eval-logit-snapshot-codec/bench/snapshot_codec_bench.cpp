#include "eval_logit_snapshot_codec/snapshot_codec.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {
eval_logit_snapshot_codec::Snapshot make_sample(std::uint64_t prompt, std::uint32_t step) {
  eval_logit_snapshot_codec::Snapshot sample;
  sample.prompt_id = prompt;
  sample.prompt_hash = prompt;
  sample.step_idx = step;
  sample.count = 64;
  sample.max_logit = 3.5F;
  sample.logsumexp = 6.0;
  sample.tail_mass = 0.01F;
  for (std::size_t i = 0; i < sample.count; ++i) {
    sample.token_ids[i] = static_cast<std::uint32_t>(prompt * 1000 + i * 2 + 1);
    sample.logits[i] = sample.max_logit - static_cast<float>(i) * 0.05F;
  }
  return sample;
}
}

int main() {
  using namespace eval_logit_snapshot_codec;
  constexpr std::size_t samples = 10800;
  std::vector<Snapshot> input;
  input.reserve(samples);
  for (std::size_t i = 0; i < samples; ++i) input.push_back(make_sample(i / 9, static_cast<std::uint32_t>(i % 9)));
  WriterOptions options;
  options.top_k = 64;
  options.value_encoding = ValueEncoding::DeltaFixed16;
  std::ostringstream output(std::ios::binary);
  const auto write_start = std::chrono::steady_clock::now();
  SnapshotWriter writer(output, options);
  for (const Snapshot& sample : input) writer.write(sample);
  writer.finish();
  const auto write_end = std::chrono::steady_clock::now();
  const std::string bytes = output.str();
  std::istringstream input_stream(bytes, std::ios::binary);
  SnapshotReader reader(input_stream);
  Snapshot decoded;
  const auto read_start = std::chrono::steady_clock::now();
  for (const Snapshot& sample : input) reader.read_snapshot(sample.prompt_id, sample.step_idx, decoded);
  const auto read_end = std::chrono::steady_clock::now();
  const auto compare_start = std::chrono::steady_clock::now();
  double checksum = 0.0;
  for (const Snapshot& sample : input) {
    reader.read_snapshot(sample.prompt_id, sample.step_idx, decoded);
    checksum += compare_snapshots(sample, decoded).kl;
  }
  const auto compare_end = std::chrono::steady_clock::now();
  const double write_seconds = std::chrono::duration<double>(write_end - write_start).count();
  const double read_seconds = std::chrono::duration<double>(read_end - read_start).count();
  const double compare_seconds = std::chrono::duration<double>(compare_end - compare_start).count();
  const double mb = static_cast<double>(bytes.size()) / (1024.0 * 1024.0);
  std::cout << std::fixed << std::setprecision(2)
            << "samples=" << samples << " bytes=" << bytes.size()
            << " bytes/sample=" << static_cast<double>(bytes.size()) / samples << '\n'
            << "write samples/sec=" << samples / write_seconds << " MB/sec=" << mb / write_seconds << '\n'
            << "read samples/sec=" << samples / read_seconds << " MB/sec=" << mb / read_seconds << '\n'
            << "compare samples/sec=" << samples / compare_seconds << " MB/sec=" << mb / compare_seconds
            << " checksum=" << checksum << '\n';
  return reader.good() ? 0 : 1;
}
