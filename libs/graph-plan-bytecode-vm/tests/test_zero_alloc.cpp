#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace zero_alloc_test {
std::atomic<bool> track{false};
std::atomic<std::uint64_t> allocations{0};

void* allocate(std::size_t size) {
    if (track.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void release(void* pointer) noexcept { std::free(pointer); }

struct State { std::uint64_t calls = 0; };
bool callback(const graph_plan_bytecode_vm::DispatchInvocation&, void* opaque) noexcept {
    ++static_cast<State*>(opaque)->calls;
    return true;
}
}  // namespace zero_alloc_test

void* operator new(std::size_t size) { return zero_alloc_test::allocate(size); }
void* operator new[](std::size_t size) { return zero_alloc_test::allocate(size); }
void operator delete(void* pointer) noexcept { zero_alloc_test::release(pointer); }
void operator delete[](void* pointer) noexcept { zero_alloc_test::release(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { zero_alloc_test::release(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { zero_alloc_test::release(pointer); }

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    constexpr std::uint32_t input_ids[] = {1};
    const TensorSlot slots[] = {{1, 0, 4}};
    const DispatchDesc dispatches[] = {{1, 2, 0, input_ids, {}}};
    const CompileResult compiled = compile_plan(PlanView{4, slots, dispatches});
    require(static_cast<bool>(compiled), "allocation fixture compiles");

    zero_alloc_test::State state{};
    std::byte memory[4]{};
    zero_alloc_test::allocations.store(0, std::memory_order_relaxed);
    zero_alloc_test::track.store(true, std::memory_order_relaxed);
    for (int iteration = 0; iteration < 1000; ++iteration) {
        const ExecuteResult result = execute(compiled.plan.bytes(), memory, 4,
                                             zero_alloc_test::callback, &state);
        require(result.status == ExecuteStatus::completed, "hot-path execution completes");
    }
    zero_alloc_test::track.store(false, std::memory_order_relaxed);
    require(zero_alloc_test::allocations.load(std::memory_order_relaxed) == 0,
            "interpreter performs no heap allocations");
    require(state.calls == 1000, "all zero-allocation callbacks ran");
    return 0;
}
