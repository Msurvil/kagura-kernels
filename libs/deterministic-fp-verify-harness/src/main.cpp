#include <fpverify/harness.hpp>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage = "Usage: fp_verify [--backend auto|scalar|avx2] P.fpvd Q.fpvd\n";

fpverify::Backend parse(std::string_view name) {
    using fpverify::Backend;
    if (name == "auto") return Backend::Auto;
    if (name == "scalar") return Backend::Scalar;
    if (name == "avx2") return Backend::AVX2;
    throw std::invalid_argument("unknown backend");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage;
            return 0;
        }
        if (argc != 3 && !(argc == 5 && std::string_view(argv[1]) == "--backend")) {
            std::cerr << usage;
            return 2;
        }
        const auto backend = argc == 5 ? parse(argv[2]) : fpverify::Backend::Auto;
        std::ifstream p(argv[argc - 2], std::ios::binary), q(argv[argc - 1], std::ios::binary);
        if (!p || !q) throw std::runtime_error("could not open both dumps");
        const auto report = fpverify::verify(p, q, backend);
        fpverify::write_json(std::cout, report);
        if (!std::cout.flush()) throw std::runtime_error("JSON flush failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fp_verify: " << error.what() << '\n';
        return 1;
    }
}
