#include "test_common.hpp"
#include <sstream>
#include <new>
#include <cstdlib>
namespace {
std::size_t allocations = 0;
}
void* operator new(std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
int main() {
  using namespace eval_logit_snapshot_codec;
  WriterOptions options; options.top_k = 32;
  const std::string bytes = test_common::encode(options, test_common::make_snapshot(6, 2, 32));
  std::istringstream in(bytes, std::ios::binary);
  SnapshotReader reader(in);
  Snapshot decoded;
  if (!reader.good()) return 1;
  allocations = 0;
  if (!reader.read_snapshot(6, 2, decoded)) return 2;
  if (allocations != 0) return 3;
  return 0;
}
