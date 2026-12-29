#include "ortho/ortho.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace ortho;

constexpr auto usage =
    "Usage: ortho_lab [options] WEIGHTS PREFIX POS NEG [POS NEG ...]\n"
    "  --left                 project on the output axis (default: right)\n"
    "  --whiten RIDGE         ZCA whiten the mean difference\n"
    "  --pca K                retain the leading K principal components\n"
    "  --max-cosine C         reject class-mean cosines above C\n"
    "  --min-snr S            reject signal-to-noise ratios below S\n"
    "  --backend NAME         auto (default), scalar, or avx2\n"
    "  --projected FILE       also save the projected matrix\n"
    "Writes PREFIX.A.txt and PREFIX.B.txt. Each file starts with rows cols.\n";

template<class T>
T number(std::string_view value) {
    T result;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("expected a number");
    return result;
}

Matrix load(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open input " + path);
    return read_matrix(file);
}

void require_new_file(const std::string& path) {
    if (std::filesystem::exists(std::filesystem::symlink_status(path))) {
        throw std::runtime_error("output already exists: " + path);
    }
}

void save(const std::string& path, const Matrix& matrix) {
    require_new_file(path);
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open output " + path);
    write_matrix(file, matrix);
    file.close();
    if (!file) throw std::runtime_error("cannot finish output " + path);
}

int run(int argc, char** argv) {
    Side side = Side::Right;
    Backend backend = Backend::Auto;
    AnalysisOptions options;
    std::string projected;
    int index = 1;
    while (index < argc && std::string_view(argv[index]).starts_with("--")) {
        const std::string_view flag = argv[index++];
        if (flag == "--help") {
            std::cout << usage;
            return 0;
        }
        if (flag == "--left") {
            side = Side::Left;
            continue;
        }
        if (index == argc) throw std::invalid_argument("missing option value");
        const std::string_view value = argv[index++];
        if (flag == "--min-snr") options.min_snr = number<double>(value);
        else if (flag == "--max-cosine") options.max_mean_cosine = number<double>(value);
        else if (flag == "--projected") projected = value;
        else if (flag == "--backend") {
            if (value == "avx2") backend = Backend::AVX2;
            else if (value == "scalar") backend = Backend::Scalar;
            else if (value == "auto") backend = Backend::Auto;
            else throw std::invalid_argument("unknown backend");
        } else if (flag == "--whiten" || flag == "--pca") {
            if (options.method != Direction::MeanDiff) throw std::invalid_argument("choose one filter");
            if (flag == "--whiten") {
                options.method = Direction::Whitened;
                options.ridge = number<double>(value);
            } else {
                options.method = Direction::PCA;
                options.components = number<std::size_t>(value);
            }
        } else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    if (argc - index < 4 || (argc - index) % 2) {
        std::cerr << usage;
        return 2;
    }
    backend = resolve_backend(backend);
    const auto weights = load(argv[index++]);
    const std::string prefix = argv[index++];
    const auto a_path = prefix + ".A.txt", b_path = prefix + ".B.txt";
    require_new_file(a_path);
    require_new_file(b_path);
    if (!projected.empty()) require_new_file(projected);

    const auto h = side == Side::Right ? weights.cols() : weights.rows();
    Matrix candidates(h, static_cast<std::size_t>((argc - index) / 2));
    std::cout << std::setprecision(17) << std::boolalpha;
    for (std::size_t j = 0; j < candidates.cols(); ++j, index += 2) {
        const auto layer = analyze_layer(load(argv[index]), load(argv[index + 1]), options);
        if (layer.direction.size() != h) throw std::invalid_argument("activation width does not match weights");
        std::cout << "pair=" << j << " mean_cosine=" << layer.mean_cosine
                  << " snr=" << layer.snr << " selected=" << layer.selected << '\n';
        if (layer.selected) {
            for (std::size_t i = 0; i < h; ++i) candidates(i, j) = layer.direction[i];
        }
    }
    const Matrix basis = orthonormalize(candidates);
    const auto result = project(weights, basis, side, backend);
    save(a_path, result.adapter.A);
    save(b_path, result.adapter.B);
    if (!projected.empty()) save(projected, result.weights);
    std::cout << "backend=" << (backend == Backend::Scalar ? "Scalar" : "AVX2")
              << " rank=" << basis.cols()
              << " preserved_energy_ratio=" << result.metrics.preserved_energy_ratio
              << " residual_alignment=" << result.metrics.residual_alignment << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "ortho_lab: " << e.what() << '\n';
        return 1;
    }
}
