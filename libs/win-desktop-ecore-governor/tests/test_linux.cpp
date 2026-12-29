#include "check.hpp"
#include "../src/linux_topology.hpp"
#include <ecore/governor.hpp>

#include <fstream>

int main() {
    namespace fs = std::filesystem;
    const auto root = fs::current_path() / "test-sysfs";
    CHECK(fs::create_directory(root));
    ecore::CpuMask allowed;
    for (const std::size_t id : {3u, 5u, 80u, 81u}) {
        allowed.set(id);
        const auto dir = root / ("cpu" + std::to_string(id));
        fs::create_directories(dir / "cpufreq");
        fs::create_directories(dir / "topology");
        std::ofstream(dir / "topology/thread_siblings_list") <<
            (id == 3 || id == 5 ? "1,3,5" : id == 80 ? "80" : "81-82");
        std::ofstream(dir / "cpu_capacity") << (id < 80 ? 1024 : 500);
        std::ofstream(dir / "cpufreq/cpuinfo_max_freq") << (id < 80 ? 2200000 : 3500000);
    }
    // Restricted CPU set omits the first sibling of the fastest physical core.
    const auto capacity = ecore::detail::read_sysfs(root, allowed);
    CHECK(capacity.logical_count() == 4);
    CHECK(capacity.performance_cores().size() == 1);
    CHECK(capacity.performance_cores()[0].efficiency_class == 1024);
    CHECK(capacity.efficiency_cores().size() == 2);
    const ecore::DesktopCoreGovernor gov(capacity, {.reserved_tail_ecores = 1});
    CHECK(gov.compute_mask()[3] && gov.compute_mask()[5] && gov.compute_mask()[80]);
    CHECK(gov.desktop_mask()[81]);

    fs::remove(root / "cpu80/cpu_capacity");
    const auto frequency = ecore::detail::read_sysfs(root, allowed);
    CHECK(frequency.performance_cores().size() == 2);
    CHECK(frequency.efficiency_cores().size() == 1);
    CHECK(frequency.efficiency_cores()[0].efficiency_class == 2200000);

    std::ofstream(root / "cpu81/cpufreq/cpuinfo_max_freq") << 3300000;
    const auto boosted = ecore::detail::read_sysfs(root, allowed);
    CHECK(boosted.performance_cores().size() == 2);
    CHECK(boosted.efficiency_cores().size() == 1);
    std::ofstream(root / "cpu3/cpufreq/cpuinfo_max_freq") << 3400000;
    CHECK(ecore::detail::read_sysfs(root, allowed).efficiency_cores().empty());

    std::ofstream(root / "cpu3/cpufreq/cpuinfo_max_freq") << 2200000;
    std::ofstream(root / "cpu81/cpufreq/cpuinfo_max_freq") << "unknown";
    const auto fallback = ecore::detail::read_sysfs(root, allowed);
    CHECK(fallback.performance_cores().size() == 3);
    CHECK(fallback.efficiency_cores().empty());
    fs::remove_all(root);
    CHECK(ecore::detail::read_sysfs(root, allowed).performance_cores().size() == 4);
}
