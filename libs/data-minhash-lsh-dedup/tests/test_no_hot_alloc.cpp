#include "data_minhash_lsh_dedup/minhash.hpp"

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> counting{false};
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
  if (void* p = std::malloc(size == 0 ? 1 : size)) {
    if (counting.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
  using namespace data_minhash_lsh_dedup;
  MinHasher hasher;
  const std::string_view text = "a moderately long static document for allocation testing";
  (void)hasher.compute(text);
  allocations.store(0, std::memory_order_relaxed);
  counting.store(true, std::memory_order_relaxed);
  const auto signature = hasher.compute(text);
  counting.store(false, std::memory_order_relaxed);
  assert(signature.lanes[0] != 0);
  assert(allocations.load(std::memory_order_relaxed) == 0);
  return 0;
}
