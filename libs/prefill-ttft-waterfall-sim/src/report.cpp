#include "ttft/report.hpp"

#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace ttft {

std::string_view name(Architecture arch) {
    switch (arch) {
    case Architecture::naive: return "naive";
    case Architecture::ring: return "ring";
    case Architecture::stacked: return "stacked";
    }
    throw std::invalid_argument("unknown architecture");
}

void write_report(std::ostream& out, std::span<const Result> rows, Format format) {
    if (format != Format::markdown && format != Format::csv) {
        throw std::invalid_argument("unknown report format");
    }
    const bool csv = format == Format::csv;
    const char* sep = csv ? "," : " | ";
    std::ostringstream line;
    line.imbue(std::locale::classic());
    if (csv) {
        out << "prompt_tokens,architecture,executed_tokens,ttft_ms,tok_s,nvme_pct,pcie_pct,"
               "gpu_pct,cpu_pct,sol_ms,sol_pct,nvme_gbps,ddr5_gbps,pcie_gbps,gpu_tflops,cpu_tflops\n";
        line << std::setprecision(std::numeric_limits<double>::max_digits10);
    } else {
        out << "| Prompt | Architecture | Executed | TTFT (ms) | tok/s | NVMe% | PCIe% | GPU% | CPU% | SOL (ms) | % SOL |\n"
               "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
        line << std::fixed << std::setprecision(6);
    }
    for (const auto& r : rows) {
        const auto& pct = r.bottleneck_pct;
        line.str({});
        line << (csv ? "" : "| ") << r.prompt_tokens << sep << name(r.architecture)
             << sep << r.executed_tokens << sep << r.ttft_ms << sep << r.tokens_per_second
             << sep << pct.nvme << sep << pct.pcie << sep << pct.gpu << sep << pct.cpu
             << sep << r.sol_ms << sep << r.sol_pct;
        if (csv) {
            const auto& h = r.hardware;
            line << sep << h.nvme_gbps << sep << h.ddr5_gbps << sep << h.pcie_gbps
                 << sep << h.gpu_tflops << sep << h.cpu_tflops;
        } else {
            line << " |";
        }
        out << line.str() << '\n';
    }
}

} // namespace ttft
