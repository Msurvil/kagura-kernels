#include "test_common.hpp"
#include <sstream>
#include <string>
int main() {
  using namespace eval_logit_snapshot_codec;
  WriterOptions options;
  options.top_k = 16;
  Snapshot original = test_common::make_snapshot(2, 4, 16);
  std::string bytes = test_common::encode(options, original);
  if (bytes.empty()) return 1;
  bytes[bytes.size() / 2] ^= static_cast<char>(0x5A);
  std::istringstream corrupted(bytes, std::ios::binary);
  SnapshotReader reader(corrupted);
  if (reader.good()) return 2;
  std::string truncated = test_common::encode(options, original);
  truncated.resize(truncated.size() - 5);
  std::istringstream short_stream(truncated, std::ios::binary);
  SnapshotReader short_reader(short_stream);
  if (short_reader.good()) return 3;
  return 0;
}
