// SPDX-License-Identifier: MIT
#include "telemetry/diff.hpp"
#include "files.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>

namespace {
constexpr auto usage =
    "Usage: telemetry_diff BEFORE.json AFTER.json [--threshold PERCENT] "
    "[--markdown REPORT.md] [--json REPORT.json]\n";
}

int main(int argc, char** argv) {
    using namespace telemetry;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc < 3 || argc % 2 == 0) {
        std::cerr << usage;
        return 2;
    }
    try {
        double threshold = 5.0;
        std::filesystem::path markdown, json;
        for (int i = 3; i < argc; i += 2) {
            const std::string_view option(argv[i]), value(argv[i + 1]);
            if (option == "--threshold") {
                const auto end = value.data() + value.size();
                const auto [ptr, ec] = std::from_chars(value.data(), end, threshold);
                if (ec != std::errc{} || ptr != end) {
                    throw std::invalid_argument("invalid threshold");
                }
            } else if (option == "--markdown") {
                markdown = value;
            } else if (option == "--json") {
                json = value;
            } else {
                throw std::invalid_argument("unknown option: " + std::string(option));
            }
        }
        for (const auto* output : {&markdown, &json}) {
            if (!output->empty()) {
                detail::require_distinct(*output, argv[1]);
                detail::require_distinct(*output, argv[2]);
            }
        }
        if (!markdown.empty() && !json.empty()) {
            detail::require_distinct(markdown, json);
        }
        const auto diff = compare(load_snapshot(argv[1]), load_snapshot(argv[2]), threshold);
        const auto report = to_markdown(diff);
        if (!markdown.empty()) {
            detail::publish(markdown, report);
        }
        if (!json.empty()) {
            detail::publish(json, to_json(diff));
        }
        std::cout << report;
        return diff.regressed() ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "telemetry_diff: " << error.what() << '\n';
        return 2;
    }
}
