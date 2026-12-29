#include "profiles.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    auto format = spec_sim::Format::markdown;
    bool frontier_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--csv") {
            format = spec_sim::Format::csv;
        } else if (arg == "--markdown") {
            format = spec_sim::Format::markdown;
        } else if (arg == "--frontier") {
            frontier_only = true;
        } else {
            std::cerr << "Usage: draft-spec-throughput-sim [--csv|--markdown] [--frontier]\n";
            return 2;
        }
    }
    const examples::Profile profile;
    const auto grid = spec_sim::enumerate_trees();
    spec_sim::write_pareto(std::cout, format, profile.view(), grid, examples::regimes, frontier_only);
    return std::cout ? 0 : 1;
}
