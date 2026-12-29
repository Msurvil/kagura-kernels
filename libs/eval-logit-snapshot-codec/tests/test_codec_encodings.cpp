#include "test_common.hpp"
#include <cmath>
#include <sstream>
int main() {
  using namespace eval_logit_snapshot_codec;
  for (ValueEncoding encoding : {ValueEncoding::FP16, ValueEncoding::DeltaFixed16}) {
    WriterOptions options;
    options.top_k = 64;
    options.value_encoding = encoding;
    Snapshot original = test_common::make_snapshot(12, 3, 64);
    std::ostringstream out(std::ios::binary);
    SnapshotWriter writer(out, options);
    if (!writer.write(original) || !writer.finish()) return 1;
    std::istringstream in(out.str(), std::ios::binary);
    SnapshotReader reader(in);
    Snapshot decoded;
    if (!reader.good() || !reader.read_snapshot(12, 3, decoded)) return 2;
    for (std::size_t i = 0; i < original.count; ++i)
      if (std::fabs(original.logits[i] - decoded.logits[i]) > 0.001F) return 3;
    const auto diff = compare_snapshots(original, decoded);
    if (!(diff.kl < 1.0e-4)) return 4;
  }
  return 0;
}
