/* SPDX-License-Identifier: MIT */
#include "hobbit/mixed_repacker.hpp"

#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

void usage() {
  std::cerr << "usage: hobbit-mixed-gguf-repacker --core CORE.gguf --tier TIER.gguf "
               "--plan PLAN.txt --mode manifest|hybrid --output OUTPUT [--dry-run] "
               "[--buffer-bytes N]\n"
               "plan rows are: <layer> <K_hi> <K_lo> <hot_expert_id> ...\n";
}

std::size_t parse_size(std::string_view text) {
  std::uint64_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0 ||
      value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw hobbit::Error("invalid --buffer-bytes value");
  }
  return static_cast<std::size_t>(value);
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::filesystem::path core;
    std::filesystem::path tier;
    std::filesystem::path plan_path;
    std::filesystem::path output;
    std::string mode;
    bool dry = false;
    std::size_t buffer_bytes = 4U * 1024U * 1024U;
    for (int i = 1; i < argc; ++i) {
      const std::string_view argument(argv[i]);
      auto require_value = [&](const char *name) -> std::string_view {
        if (i + 1 >= argc) throw hobbit::Error(std::string("missing value for ") + name);
        return std::string_view(argv[++i]);
      };
      if (argument == "--core") core = require_value("--core");
      else if (argument == "--tier") tier = require_value("--tier");
      else if (argument == "--plan") plan_path = require_value("--plan");
      else if (argument == "--mode") mode = require_value("--mode");
      else if (argument == "--output") output = require_value("--output");
      else if (argument == "--buffer-bytes") buffer_bytes = parse_size(require_value("--buffer-bytes"));
      else if (argument == "--dry-run") dry = true;
      else if (argument == "--help" || argument == "-h") { usage(); return 0; }
      else throw hobbit::Error("unknown argument: " + std::string(argument));
    }
    if (core.empty() || tier.empty() || plan_path.empty() || mode.empty()) {
      usage(); return 2;
    }
    const auto high = hobbit::GgufFile::open(core, buffer_bytes);
    const auto low = hobbit::GgufFile::open(tier, buffer_bytes);
    const auto plan = hobbit::read_plan(plan_path, high.topology());
    const auto stats = hobbit::dry_run(high, low, plan);
    std::cout << "output_bytes=" << stats.output_bytes << '\n'
              << "manifest_bytes=" << stats.manifest_bytes << '\n'
              << "raw_payload_bytes=" << stats.raw_payload_bytes << '\n'
              << "high_precision_bytes=" << stats.high_precision_bytes << '\n'
              << "low_precision_bytes=" << stats.low_precision_bytes << '\n'
              << "source_bytes_read=" << stats.source_bytes_read << '\n'
              << "alignment_padding_bytes=" << stats.alignment_padding_bytes << '\n'
              << std::fixed << std::setprecision(6)
              << "read_amplification=" << stats.read_amplification << '\n';
    if (dry) return 0;
    if (output.empty()) throw hobbit::Error("--output is required unless --dry-run is used");
    hobbit::RepackOptions options;
    options.copy_buffer_bytes = buffer_bytes;
    if (mode == "manifest" || mode == "virtual-manifest" || mode == "VirtualManifest") {
      hobbit::write_virtual_manifest(output, high, low, plan, options);
      hobbit::verify_virtual_manifest(output);
    } else if (mode == "hybrid" || mode == "pack" || mode == "HybridPackFile") {
      hobbit::write_hybrid_pack(output, high, low, plan, options);
    } else {
      throw hobbit::Error("--mode must be manifest or hybrid");
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "hobbit-mixed-gguf-repacker: " << error.what() << '\n';
    return 1;
  }
}
