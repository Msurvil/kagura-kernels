#include "lora_svd/lora_svd.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::stringstream stream(line);
    while (std::getline(stream, field, ',')) fields.push_back(field);
    return fields;
}

std::vector<lora_svd::LayerSpectrum> demo_layers(std::size_t count) {
    std::vector<lora_svd::LayerSpectrum> layers;
    std::mt19937_64 rng(20261229);
    std::uniform_real_distribution<double> noise(0.0, 0.4);
    for (std::size_t layer = 0; layer < count; ++layer) {
        lora_svd::LayerSpectrum spectrum;
        spectrum.name = "layer_" + std::to_string(layer);
        spectrum.rows = (layer % 3 == 0) ? 4096 : 1024;
        spectrum.cols = (layer % 4 == 0) ? 4096 : 1024;
        spectrum.singular_values.resize(64);
        for (std::size_t i = 0; i < spectrum.singular_values.size(); ++i) {
            spectrum.singular_values[i] = 16.0 / (1.0 + static_cast<double>(i)) + noise(rng);
        }
        layers.push_back(std::move(spectrum));
    }
    return layers;
}

std::vector<lora_svd::LayerSpectrum> read_spectra(const std::string& filename) {
    std::ifstream input(filename);
    if (!input) throw std::runtime_error("unable to open spectra CSV");
    std::vector<lora_svd::LayerSpectrum> layers;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto fields = split(line);
        if (fields.size() < 4) throw std::runtime_error("spectra CSV needs name,rows,cols and at least one sigma");
        lora_svd::LayerSpectrum layer;
        layer.name = fields[0];
        layer.rows = static_cast<std::size_t>(std::stoull(fields[1]));
        layer.cols = static_cast<std::size_t>(std::stoull(fields[2]));
        for (std::size_t i = 3; i < fields.size(); ++i) layer.singular_values.push_back(std::stod(fields[i]));
        layers.push_back(std::move(layer));
    }
    return layers;
}

void print_usage() {
    std::cout << "Usage: lora_allocator [--budget N] [--spectra FILE] [--json FILE] [--csv FILE]\n"
                 "CSV input rows are name,rows,cols,sigma_1,sigma_2,...\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::size_t budget = 0;
        std::string spectra_file;
        std::string json_file;
        std::string csv_file;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                print_usage();
                return 0;
            }
            if (argument == "--budget" && i + 1 < argc) {
                budget = static_cast<std::size_t>(std::stoull(argv[++i]));
            } else if (argument == "--spectra" && i + 1 < argc) {
                spectra_file = argv[++i];
            } else if (argument == "--json" && i + 1 < argc) {
                json_file = argv[++i];
            } else if (argument == "--csv" && i + 1 < argc) {
                csv_file = argv[++i];
            } else {
                throw std::runtime_error("unknown or incomplete argument: " + argument);
            }
        }
        const auto layers = spectra_file.empty() ? demo_layers(12) : read_spectra(spectra_file);
        if (budget == 0) {
            for (const auto& layer : layers) budget += 32 * (layer.rows + layer.cols);
        }
        const auto optimal = lora_svd::optimize_rank_allocation(layers, budget);
        const auto baselines = lora_svd::compare_rank_allocators(layers, budget);
        const std::string json = lora_svd::allocation_report_json(layers, optimal, &baselines);
        std::cout << json;
        if (!json_file.empty()) {
            std::ofstream output(json_file);
            if (!output) throw std::runtime_error("unable to write JSON report");
            output << json;
        }
        if (!csv_file.empty()) {
            std::ofstream output(csv_file);
            if (!output) throw std::runtime_error("unable to write CSV report");
            output << lora_svd::allocation_report_csv(layers, optimal);
        }
    } catch (const std::exception& error) {
        std::cerr << "lora_allocator: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
