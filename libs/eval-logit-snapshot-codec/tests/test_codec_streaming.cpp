#include "test_common.hpp"
#include <sstream>
int main() {
  using namespace eval_logit_snapshot_codec;
  WriterOptions options; options.top_k = 16;
  std::ostringstream out(std::ios::binary);
  SnapshotWriter writer(out, options);
  for (std::uint32_t i = 0; i < 20; ++i) if (!writer.write(test_common::make_snapshot(99, i, 16))) return 1;
  if (!writer.finish()) return 2;
  std::istringstream in(out.str(), std::ios::binary);
  SnapshotReader reader(in);
  Snapshot decoded;
  for (std::uint32_t i = 0; i < 20; ++i) if (!reader.read_snapshot(99, i, decoded)) return 3;
  return 0;
}
