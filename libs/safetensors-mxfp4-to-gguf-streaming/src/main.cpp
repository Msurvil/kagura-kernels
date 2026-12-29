#include "mxpack/repack.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace mxpack;
using std::string_view;

constexpr auto usage = R"(Usage:
  safetensors-mxfp4-to-gguf-streaming --output FILE [options] (--index FILE | SHARD...)
  safetensors-mxfp4-to-gguf-streaming --verify FILE

  --threads N          Packing and I/O workers, 1..32 (default 2)
  --buffer-mib N       Total ring memory, 1..256 (default 8)
  --layer-range A:B    Include layers A through B, inclusive
  --experts I,J,...    Include only these expert IDs
  --layer-order I,J    Visit listed layers first, in order
  --expert-order I,J   Visit listed experts first within each layer
  --stop-after N       Pause after N new slices, leaving a checkpoint
  --resume             Validate the checkpoint and continue
)";

unsigned number(string_view s) {
    unsigned n = 0;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end) throw std::runtime_error("invalid unsigned number");
    return n;
}

std::vector<std::uint32_t> ids(string_view s) {
    std::vector<std::uint32_t> result;
    for (;;) {
        auto sep = s.find(',');
        result.push_back(number(s.substr(0, sep)));
        if (sep == s.npos) return result;
        s.remove_prefix(sep + 1);
    }
}

int run(int argc, char** argv) {
    if (argc == 1 || string_view(argv[1]) == "--help") {
        std::cout << usage;
        return argc == 1 ? 1 : 0;
    }
    if (argc == 3 && string_view(argv[1]) == "--verify") {
        auto entries = verify(argv[2]);
        std::cout << "Verified " << entries << " tensors\n";
        return 0;
    }

    Options opts;
    for (int i = 1; i < argc; ++i) {
        string_view flag = argv[i];
        auto value = [&]() -> string_view {
            if (++i == argc) throw std::runtime_error("missing option value");
            return argv[i];
        };
        if (flag == "--output" || flag == "-o") opts.output = value();
        else if (flag == "--index") opts.index = value();
        else if (flag == "--threads") opts.num_threads = number(value());
        else if (flag == "--buffer-mib") opts.buffer_bytes = std::size_t(number(value())) << 20;
        else if (flag == "--experts") opts.expert_id_whitelist = ids(value());
        else if (flag == "--layer-order") opts.layer_order = ids(value());
        else if (flag == "--expert-order") opts.expert_order = ids(value());
        else if (flag == "--stop-after") opts.stop_after = number(value());
        else if (flag == "--resume") opts.resume = true;
        else if (flag == "--layer-range") {
            auto s = value();
            auto sep = s.find(':');
            if (sep == s.npos) throw std::runtime_error("expected A:B");
            opts.layer_range = {number(s.substr(0, sep)), number(s.substr(sep + 1))};
        } else if (flag.starts_with('-')) throw std::runtime_error("unknown option");
        else opts.shards.emplace_back(flag);
    }

    auto stats = repack(opts);
    std::cout << (stats.complete ? "Complete" : "Paused") << "  entries=" << stats.entries
              << " resumed=" << stats.resumed << " written=" << stats.written
              << " bytes=" << stats.bytes_written << " pool_bytes=" << stats.pool_bytes << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Repack error: " << error.what() << '\n';
        return 1;
    }
}
