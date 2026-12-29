#include "test_common.hpp"
#include <iostream>
#include <sstream>
int main() {
  using namespace eval_logit_snapshot_codec;
  using test_common::make_snapshot;
  WriterOptions options;
  options.top_k = 32;
  options.value_encoding = ValueEncoding::FP32;
  std::ostringstream out(std::ios::binary);
  SnapshotWriter writer(out, options);
  Snapshot original = make_snapshot(7, 11, 32);
  if (!writer.write(original) || !writer.finish()) return 1;
  std::istringstream in(out.str(), std::ios::binary);
  SnapshotReader reader(in);
  Snapshot decoded;
  if (!reader.good() || reader.size() != 1 || !reader.read_snapshot(7, 11, decoded)) return 2;
  if (!test_common::equal_fp32(original, decoded)) return 3;
  if (reader.read_snapshot(7, 12, decoded)) return 4;
  return 0;
}
