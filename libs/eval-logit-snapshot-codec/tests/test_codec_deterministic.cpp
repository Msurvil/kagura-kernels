#include "test_common.hpp"
#include <sstream>
#include <string>
int main() {
  using namespace eval_logit_snapshot_codec;
  WriterOptions options; options.top_k = 32; options.value_encoding = ValueEncoding::FP32;
  std::ostringstream out(std::ios::binary);
  SnapshotWriter writer(out, options);
  for (std::uint64_t prompt = 1; prompt <= 12; ++prompt)
    for (std::uint32_t step = 0; step < 9; ++step)
      if (!writer.write(test_common::make_snapshot(prompt, step, 32))) return 1;
  if (!writer.finish() || writer.sample_count() != 108) return 2;
  const std::string bytes = out.str();
  std::istringstream in(bytes, std::ios::binary);
  SnapshotReader reader(in);
  if (!reader.good() || reader.size() != 108) return 3;
  for (std::uint64_t prompt = 1; prompt <= 12; ++prompt)
    for (std::uint32_t step = 0; step < 9; ++step) {
      Snapshot got;
      if (!reader.read_snapshot(prompt, step, got) || got.prompt_id != prompt || got.step_idx != step) return 4;
    }
  std::ostringstream out2(std::ios::binary);
  SnapshotWriter writer2(out2, options);
  for (std::uint64_t prompt = 1; prompt <= 12; ++prompt)
    for (std::uint32_t step = 0; step < 9; ++step) writer2.write(test_common::make_snapshot(prompt, step, 32));
  writer2.finish();
  if (bytes != out2.str()) return 5;
  return 0;
}
