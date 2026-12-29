#include "test_common.hpp"
#include <cmath>
int main() {
  using namespace eval_logit_snapshot_codec;
  Snapshot a = test_common::make_snapshot(3, 1, 32);
  Snapshot b = a;
  auto same = compare_snapshots(a, b);
  if (!same.top1_match || same.top5_matches != 5 || std::fabs(same.kl) > 1e-12 || std::fabs(same.jsd) > 1e-12) return 1;
  b.token_ids[0] += 1000;
  b.logits[0] -= 0.4F;
  auto different = compare_snapshots(a, b);
  if (different.top1_match || different.top5_matches >= 5 || !(different.kl > 0.0) || !(different.jsd > 0.0)) return 2;
  Snapshot reordered = a;
  std::swap(reordered.token_ids[0], reordered.token_ids[1]);
  std::swap(reordered.logits[0], reordered.logits[1]);
  auto reordered_metrics = compare_snapshots(a, reordered);
  if (!reordered_metrics.top1_match || reordered_metrics.top5_matches != 5) return 3;
  return 0;
}
