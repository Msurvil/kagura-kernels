#include "test_common.hpp"
#include <sstream>
int main() {
  using namespace eval_logit_snapshot_codec;
  Snapshot s = test_common::make_snapshot(1, 0, 16);
  WriterOptions bad_low; bad_low.top_k = 15;
  std::ostringstream low(std::ios::binary);
  SnapshotWriter low_writer(low, bad_low);
  if (low_writer.good()) return 1;
  WriterOptions options; options.top_k = 256;
  s = test_common::make_snapshot(9, 99, 256);
  std::ostringstream out(std::ios::binary);
  SnapshotWriter writer(out, options);
  if (!writer.write(s) || !writer.finish()) return 2;
  std::istringstream in(out.str(), std::ios::binary);
  SnapshotReader reader(in);
  Snapshot decoded;
  if (!reader.good() || !reader.read_at(0, decoded) || decoded.count != 256) return 3;
  return 0;
}
