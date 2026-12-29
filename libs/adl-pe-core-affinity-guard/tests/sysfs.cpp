// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "linux.hpp"

#include <filesystem>
#include <fstream>
#include <string_view>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;

class fixture {
public:
    fixture() {
        CHECK(fs::create_directory(root));
    }

    ~fixture() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }

    void cpu(unsigned id, std::string_view siblings, std::string_view score, bool legacy = false) {
        const auto dir = root / ("cpu" + std::to_string(id));
        fs::create_directories(dir / "topology");
        const auto file = legacy ? "thread_siblings_list" : "core_cpus_list";
        CHECK(std::ofstream(dir / "topology" / file) << siblings << '\n');
        if (!score.empty()) CHECK(std::ofstream(dir / "cpu_capacity") << score << '\n');
    }

    const fs::path root = fs::temp_directory_path() / ("adl-sysfs-" + std::to_string(getpid()));
};
} // namespace

void sysfs_groups() {
    fixture f;
    f.cpu(0, "0-2,7", "1024");
    f.cpu(2, "0-2,7", "1024");
    f.cpu(7, "0-2,7", "1024");
    f.cpu(4, "4", "512", true);
    f.cpu(64, "64,1025-1026", "512");
    f.cpu(1026, "64,1025-1026", "512");
    const adl::cpu_mask visible{0, 2, 4, 7, 64, 1026};
    const auto t = adl::detail::read_sysfs(f.root, visible);
    CHECK(t.cores().size() == 3);
    CHECK(t.available() == visible);
    CHECK(t.cores()[0].cpus == std::vector<unsigned>{0, 2, 7});
    CHECK(t.kind(0) == adl::core_kind::performance);
    CHECK(t.efficiency_cores() == 2);
    CHECK(t.plan(1).reserved == adl::cpu_mask{64, 1026});
    CHECK(t.plan(2).workers == adl::cpu_mask{0, 2, 7});
}

void sysfs_invalid() {
    fixture f;
    f.cpu(0, "0", "1024");
    f.cpu(2, "2", "512");
    const adl::cpu_mask visible{0, 1, 2};
    for (const auto* list : {"1,", "1,1", "1,0", "1-0", "1-", "0,1", "3", "-1", "1,3z", "1-8192",
                             "1-4294967296", "x", "1 2", ""}) {
        f.cpu(1, list, "512");
        const auto t = adl::detail::read_sysfs(f.root, visible);
        CHECK(t.plan(1).workers == visible);
        CHECK(t.efficiency_cores() == 0);
    }
    for (const auto* value : {"0", "-1", "512.0", "1 2", "4294967296", "1024x"}) {
        f.cpu(1, "1", value);
        CHECK(adl::detail::read_sysfs(f.root, visible).plan(2).reserved.empty());
    }
}

void sysfs_partial() {
    fixture f;
    const adl::cpu_mask visible{0, 1, 2, 3};
    CHECK(adl::detail::read_sysfs(f.root, visible).plan(1).workers == visible);
    f.cpu(0, "0", "1024");
    f.cpu(1, "1,3", "512");
    f.cpu(2, "2", "512");
    f.cpu(3, "1,3", "");
    CHECK(adl::detail::read_sysfs(f.root, visible).efficiency_cores() == 0);
    f.cpu(3, "1,3", "1024");
    CHECK(adl::detail::read_sysfs(f.root, visible).efficiency_cores() == 0);
    f.cpu(3, "3", "512");
    CHECK(adl::detail::read_sysfs(f.root, visible).efficiency_cores() == 0);
    f.cpu(3, "1,3", "512");
    CHECK(adl::detail::read_sysfs(f.root, visible).efficiency_cores() == 2);
}
