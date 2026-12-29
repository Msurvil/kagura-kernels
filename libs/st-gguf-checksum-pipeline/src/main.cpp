#include <stgguf/pipeline.hpp>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        stgguf::Options options;
        std::vector<std::filesystem::path> paths;
        for (int i = 1; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if (arg == "--target" && i + 1 < argc) {
                std::string_view target(argv[++i]);
                if (target == "preserve") options.target = stgguf::Target::preserve;
                else if (target == "f16") options.target = stgguf::Target::f16;
                else if (target == "mxfp8") options.target = stgguf::Target::mxfp8;
                else if (target == "q8_0") options.target = stgguf::Target::q8_0;
                else throw std::invalid_argument("unknown target");
            } else if (arg == "--stop-after" && i + 1 < argc) {
                std::string_view arg_count(argv[++i]);
                const auto end = arg_count.data() + arg_count.size();
                auto parsed = std::from_chars(arg_count.data(), end, options.stop_after);
                if (parsed.ec != std::errc{} || parsed.ptr != end)
                    throw std::invalid_argument("invalid stop count");
            } else if (arg.starts_with("--")) {
                throw std::invalid_argument("unknown or incomplete option");
            } else {
                if (paths.size() > stgguf::max_shards) throw std::length_error("too many shards");
                paths.emplace_back(argv[i]);
            }
        }
        if (paths.size() < 2) {
            std::cerr << "Usage: st-gguf [--target preserve|f16|mxfp8|q8_0] [--stop-after N] "
                         "OUTPUT.gguf SHARD.safetensors ...\n";
            return 2;
        }
        auto stats = stgguf::convert(std::span(paths).subspan(1), paths.front(), options);
        std::cout << (stats.complete ? "complete" : "paused")
                  << " resumed=" << stats.resumed_tensors << " written=" << stats.written_tensors
                  << " peak_buffer_bytes=" << stats.peak_buffer_bytes << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "st-gguf: " << e.what() << '\n';
        return 1;
    }
}
