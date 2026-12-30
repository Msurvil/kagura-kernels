#include "test.hpp"

#include <limits>
#include <memory>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
  ++allocations;
  if (auto* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// Include over-aligned allocation paths without platform-specific allocators.
void* operator new(std::size_t size, std::align_val_t align) {
  const auto alignment = static_cast<std::size_t>(align);
  if (size > std::numeric_limits<std::size_t>::max() - alignment - sizeof(void*)) {
    throw std::bad_alloc();
  }
  auto space = size + alignment;
  auto* base = ::operator new(space + sizeof(void*));
  void* p = static_cast<char*>(base) + sizeof(void*);
  std::align(alignment, size, p, space);
  static_cast<void**>(p)[-1] = base;
  return p;
}

void* operator new[](std::size_t size, std::align_val_t align) {
  return ::operator new(size, align);
}
void operator delete(void* p, std::align_val_t) noexcept {
  if (p) ::operator delete(static_cast<void**>(p)[-1]);
}
void operator delete[](void* p, std::align_val_t align) noexcept { ::operator delete(p, align); }
void operator delete(void* p, std::size_t, std::align_val_t align) noexcept {
  ::operator delete(p, align);
}
void operator delete[](void* p, std::size_t, std::align_val_t align) noexcept {
  ::operator delete(p, align);
}

int main() {
  constexpr auto source = "int f(int v) {\n  // 🚀\n  if (v) { return 123; }\n  return v;\n}\n";
  for (const auto mode : {fim::MiddleDistribution::Fixed, fim::MiddleDistribution::Uniform,
                           fim::MiddleDistribution::Geometric}) {
    fim::GeneratorConfig config;
    config.middle_distribution = mode;
    config.middle_len = 5;
    config.max_middle_len = 48;
    const auto before = allocations;
    fim::SingleFileGenerator generator({"sample.cpp", source}, config);
    CHECK(allocations > before);
    fim::FimSampleView row;
    fim::GenerationStats stats;
    fim::ChunkCursor chunks(generator.boundary_map(), 10);
    const auto baseline = allocations;
    for (int pass = 0; pass < 100; ++pass) {
      std::string_view chunk;
      std::size_t size = 0;
      while (chunks.next(chunk)) {
        CHECK(chunk.size() <= 10 && chunk.data() == source + size);
        size += chunk.size();
      }
      CHECK(size == std::string_view(source).size());
      chunks.reset();
    }
    for (int i = 0; i < 25000; ++i) {
      CHECK(generator.next(row) && row.reconstructs());
      stats.observe(row);
    }
    generator.reset();
    CHECK(allocations == baseline);
    CHECK(stats.samples == 25000);
    for (const auto& span : stats.by_span) CHECK(span.samples != 0);
  }
}
