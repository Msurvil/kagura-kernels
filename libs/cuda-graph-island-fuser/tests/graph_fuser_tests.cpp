#include "graph_fuser/replay.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#ifdef _MSC_VER
#include <malloc.h>
#endif

// Single-threaded test executable. Count standard C++ heap calls only during replay.
namespace audit {
bool active = false;
std::size_t allocations = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    if (active) {
        ++allocations;
    }
    size = std::max(size, std::size_t{1});
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(size);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(size, alignment);
#else
        if (size <= std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}
void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace audit

void* operator new(std::size_t n) { return audit::allocate(n); }
void* operator new[](std::size_t n) { return audit::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return audit::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { audit::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { audit::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { audit::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { audit::release_aligned(p); }

namespace {
using namespace graph_fuser;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<class Function>
void reject(Function f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void topology() {
    const auto dag = make_decode_dag();
    CHECK(dag.nodes.size() == 160);
    const auto order = topological_order(dag);
    CHECK(order.size() == 160);
    for (std::size_t i = 0; i < order.size(); ++i) {
        CHECK(order[i] == i);
    }
    const auto split = split_graph_islands(dag);
    const auto fused = fuse_graph_islands(dag);
    validate_plan(dag, split);
    validate_plan(dag, fused);
    CHECK(count_round(split).launches == 80);
    CHECK(count_round(split).eager_copies == 80);
    CHECK(count_round(split).submission_gaps() == 159);
    CHECK(count_round(fused).launches == 1);
    CHECK(count_round(fused).eager_copies == 0);
    CHECK(count_round(fused).submission_gaps() == 0);
    CHECK(fused.steps.front().nodes == order);

    // A control edge between independent operations really changes the schedule.
    Dag branch{{KernelNode{Kernel::Post, 0}, MemcpyD2H{}, MemcpyH2D{},
                MemcpyD2H{}, KernelNode{Kernel::Pre, 1}}, {}};
    branch.edges = infer_dependencies(branch.nodes);
    branch.edges.push_back({4, 3, Hazard::Control, BufferSlot::None});
    const auto reordered = fuse_graph_islands(branch);
    validate_plan(branch, reordered);
    CHECK(reordered.steps.front().nodes == std::vector<NodeId>({0, 1, 2, 4, 3}));
}

void hazards() {
    const auto dag = make_decode_dag();
    const auto count = [&](Hazard kind) {
        return std::count_if(dag.edges.begin(), dag.edges.end(),
                             [&](const Dependency& e) { return e.hazard == kind; });
    };
    CHECK(count(Hazard::RAW) == 159);
    CHECK(count(Hazard::WAR) == 157);
    CHECK(count(Hazard::WAW) == 156);
    for (const auto& plan : {split_graph_islands(dag), fuse_graph_islands(dag)}) {
        validate_plan(dag, plan);
        CHECK(plan.edges.size() == dag.edges.size());
        for (const auto& edge : dag.edges) {
            const auto original = [&](Location loc) { return plan.steps.at(loc.step).nodes.at(loc.offset); };
            CHECK(std::count_if(plan.edges.begin(), plan.edges.end(), [&](const ScheduledEdge& e) {
                return original(e.from) == edge.from && original(e.to) == edge.to &&
                       e.hazard == edge.hazard && e.slot == edge.slot;
            }) == 1);
        }
    }
    Dag multi{{KernelNode{Kernel::Post, 0}, MemcpyD2H{}, MemcpyD2H{}, KernelNode{Kernel::Post, 1}}, {}};
    multi.edges = infer_dependencies(multi.nodes);
    for (NodeId reader : {1u, 2u}) {
        const Dependency expected{reader, 3, Hazard::WAR, BufferSlot::Outbound};
        CHECK(std::count(multi.edges.begin(), multi.edges.end(), expected) == 1);
    }
    validate_plan(multi, fuse_graph_islands(multi));
}

void equivalence() {
    const auto dag = make_decode_dag();
    Simulator split(dag, split_graph_islands(dag)), fused(dag, fuse_graph_islands(dag));
    auto input = make_input(0xffffffffu);
    for (Word i = 0; i < 256; ++i) {
        const auto params = make_parameters(0xffffffffu - i);
        const auto expected = reference_round(input, params);
        CHECK(split.replay(input, params) == expected);
        CHECK(fused.replay(input, params) == expected);
        input = expected;
    }
    CHECK(split.stats().launches == 80 * 256 && split.stats().eager_copies == 80 * 256);
    CHECK(fused.stats().launches == 256 && fused.stats().eager_copies == 0);
    CHECK(split.stats().host_syncs == 256 && fused.stats().host_syncs == 256);
}

void updates() {
    const auto dag = make_decode_dag();
    for (const auto& plan : {split_graph_islands(dag), fuse_graph_islands(dag)}) {
        Simulator sim(dag, plan);
        const auto setup = sim.stats().instantiations;
        CHECK(setup == count_round(plan).launches);
        const auto input = make_input(42);
        const auto baseline = make_parameters(17);
        const auto first = sim.replay(input, baseline);
        for (std::size_t row = 0; row < layer_count; ++row) {
            auto changed = baseline;
            changed.rows[row].post ^= 1u;
            const auto result = sim.replay(input, changed);
            CHECK(result != first);
            CHECK(result == reference_round(input, changed));
        }
        CHECK(sim.replay(input, baseline) == first);
        CHECK(sim.stats().parameter_uploads == 42);
        CHECK(sim.stats().instantiations == setup);
        CHECK(sim.stats().live_instantiations == 0);
    }
}

void invalid_graph() {
    const auto valid = make_decode_dag();
    reject([] { validate_dag({}); });
    auto bad = valid;
    bad.edges.push_back({159, 0, Hazard::Control, BufferSlot::None});
    reject([&] { fuse_graph_islands(bad); });
    bad = valid;
    bad.edges.front().to = 160;
    reject([&] { split_graph_islands(bad); });
    bad = valid;
    bad.edges.push_back(bad.edges.front());
    reject([&] { validate_dag(bad); });
    for (const auto hazard : {Hazard::RAW, Hazard::WAR, Hazard::WAW}) {
        bad = valid;
        bad.edges.erase(std::find_if(bad.edges.begin(), bad.edges.end(),
                                     [&](const auto& e) { return e.hazard == hazard; }));
        reject([&] { validate_dag(bad); });
    }
    bad = valid;
    bad.edges.push_back({0, 2, Hazard::RAW, BufferSlot::Parameters});
    reject([&] { validate_dag(bad); });
    bad = valid;
    bad.nodes.front() = MemcpyH2D{};
    reject([&] { validate_dag(bad); });
    bad.nodes.front() = KernelNode{Kernel::Post, 40};
    reject([&] { validate_dag(bad); });
    bad.nodes.front() = KernelNode{Kernel::Pre, 0};
    reject([&] { validate_dag(bad); });
    bad = make_decode_dag(7);
    const auto fence = std::find_if(bad.edges.begin(), bad.edges.end(), [](const auto& edge) {
        return edge.hazard == Hazard::Control;
    });
    CHECK(fence != bad.edges.end());
    bad.edges.erase(fence);
    reject([&] { fuse_graph_islands(bad); });
}

void allocation_audit() {
    audit::active = true;
    void* probe = ::operator new(16);
    ::operator delete(probe);
    audit::active = false;
    CHECK(audit::allocations == 1);
    for (const auto interval : {0u, 1u}) {
        const auto dag = make_decode_dag(interval);
        Simulator split(dag, split_graph_islands(dag)), fused(dag, fuse_graph_islands(dag));
        auto input = make_input(8);
        bool match = true;
        audit::allocations = 0;
        audit::active = true;
        for (Word i = 0; i < 512; ++i) {
            const auto params = make_parameters(i);
            const auto result = fused.replay(input, params);
            match &= result == split.replay(input, params);
            input = result;
        }
        audit::active = false;
        CHECK(audit::allocations == 0);
        CHECK(match);
    }
}

void host_barriers() {
    for (const auto interval : {1u, 2u, 7u, 40u}) {
        const auto dag = make_decode_dag(interval);
        const auto fused = fuse_graph_islands(dag);
        const auto split = split_graph_islands(dag);
        const auto barriers = layer_count / interval;
        CHECK(count_round(fused).launches == barriers + 1);
        CHECK(count_round(fused).host_barriers == barriers);
        CHECK(count_round(fused).eager_copies == 0);
        CHECK(count_round(split).host_barriers == barriers);
        for (std::size_t i = 1; i < fused.steps.size(); i += 2) {
            const auto& step = fused.steps[i];
            CHECK(step.kind == StepKind::Host && step.nodes.size() == 1);
            CHECK(std::holds_alternative<MemcpyD2H>(dag.nodes[fused.steps[i-1].nodes.back()]));
            CHECK(std::holds_alternative<MemcpyH2D>(dag.nodes[fused.steps[i+1].nodes.front()]));
        }
        Simulator a(dag, split), b(dag, fused);
        const auto input = make_input(123);
        const auto params = make_parameters(456);
        const auto expected = reference_round(input, params, interval);
        CHECK(expected != reference_round(input, params));
        CHECK(a.replay(input, params) == expected && b.replay(input, params) == expected);
        CHECK(a.stats().host_syncs == barriers + 1 && b.stats().host_syncs == barriers + 1);
        CHECK(b.stats().live_instantiations == 0);
        // These edges share endpoints but must survive as distinct dependencies.
        const auto barrier = fused.steps[1].nodes.front();
        for (const auto hazard : {Hazard::RAW, Hazard::WAW}) {
            const Dependency expected_edge{barrier - 1, barrier, hazard, BufferSlot::Staging};
            CHECK(std::count(dag.edges.begin(), dag.edges.end(), expected_edge) == 1);
        }
    }
}

void invalid_plan() {
    const auto dag = make_decode_dag();
    const auto good = fuse_graph_islands(dag);
    auto bad = good;
    bad.edges.front().slot = BufferSlot::None;
    reject([&] { validate_plan(dag, bad); });
    bad = good;
    bad.edges.pop_back();
    reject([&] { validate_plan(dag, bad); });
    bad = good;
    std::swap(bad.steps.front().nodes[1], bad.steps.front().nodes[2]);
    reject([&] { validate_plan(dag, bad); });
    bad = good;
    bad.steps.front().nodes.push_back(0);
    reject([&] { validate_plan(dag, bad); });
    bad = good;
    bad.steps.front().nodes.pop_back();
    bad.steps.push_back({StepKind::Graph, {159}});
    reject([&] { validate_plan(dag, bad); });
    bad = good;
    bad.edges.back().to = {0, 300};
    reject([&] { validate_plan(dag, bad); });
    const auto routed = make_decode_dag(1);
    bad = fuse_graph_islands(routed);
    bad.steps[1].kind = StepKind::Graph;
    reject([&] { Simulator sim(routed, bad); });
}

struct Test {
    std::string_view name;
    void (*run)();
};
constexpr Test tests[] = {
    {"topology", topology}, {"hazards", hazards}, {"equivalence", equivalence},
    {"updates", updates}, {"invalid_graph", invalid_graph}, {"allocation_audit", allocation_audit},
    {"host_barriers", host_barriers}, {"invalid_plan", invalid_plan}
};
} // namespace

int main(int argc, char** argv) {
    try {
        for (const auto& test : tests) {
            if (argc == 2 && argv[1] == test.name) {
                test.run();
                return 0;
            }
        }
        std::cerr << "Expected one named test\n";
    } catch (const std::exception& error) {
        std::cerr << "Test failed at " << error.what() << '\n';
    }
    return 1;
}
