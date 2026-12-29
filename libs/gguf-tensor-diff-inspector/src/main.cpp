#include "ggdiff/report.hpp"

#include <charconv>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage =
    "Usage: gguf-tensor-diff-inspector MODEL_A MODEL_B [options]\n"
    "  --format markdown|json    Default markdown\n"
    "  --samples N|all           Per-tensor sample limit (default 4096)\n"
    "  --seed N                  Unsigned sampling seed (default 0)\n"
    "  --max-rmse X              Upper bound on RMSE\n"
    "  --max-abs-err X           Upper bound on peak error\n"
    "  --min-cosine X            Lower bound on cosine similarity\n"
    "  --min-sqnr X              Lower bound on SQNR in dB relative to A\n"
    "  --strict                  Fail on any topology change\n";

template<class T>
T parse_number(std::string_view s) {
    T value{};
    auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("invalid number: " + std::string(s));
    return value;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage;
            return 0;
        }
        if (argc < 3) {
            std::cerr << usage;
            return 2;
        }
        ggdiff::Options opts;
        auto& limits = opts.thresholds;
        bool json = false;
        for (int i = 3; i < argc; ++i) {
            const std::string_view key(argv[i]);
            if (key == "--strict") {
                limits.strict_topology = true;
                continue;
            }
            if (++i == argc) throw std::invalid_argument("missing option value");
            const std::string_view value(argv[i]);
            if (key == "--format" && (value == "json" || value == "markdown"))
                json = value == "json";
            else if (key == "--samples")
                opts.sampling.max_samples = value == "all" ? std::numeric_limits<std::uint64_t>::max()
                                                           : parse_number<std::uint64_t>(value);
            else if (key == "--seed") opts.sampling.seed = parse_number<std::uint64_t>(value);
            else if (key == "--max-rmse") limits.max_rmse = parse_number<double>(value);
            else if (key == "--max-abs-err") limits.max_abs_err = parse_number<double>(value);
            else if (key == "--min-cosine") limits.min_cosine = parse_number<double>(value);
            else if (key == "--min-sqnr") limits.min_sqnr_db = parse_number<double>(value);
            else throw std::invalid_argument("invalid option or format: " + std::string(key));
        }
        ggdiff::Archive a(argv[1]), b(argv[2]);
        const auto report = ggdiff::compare(a, b, opts);
        if (json) ggdiff::write_json(std::cout, report);
        else ggdiff::write_markdown(std::cout, report);
        if (!std::cout.flush()) throw std::runtime_error("report write failed");
        return report.passed() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
