#include "check.hpp"
#include "ttft/report.hpp"

#include <charconv>
#include <locale>
#include <sstream>
#include <string>

namespace {
struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace

int main() {
    const ttft::Simulator simulator;
    const std::array rows{simulator.simulate({58}, ttft::Architecture::naive),
                          simulator.simulate({86}, ttft::Architecture::ring),
                          simulator.simulate({65'536, 16'384, 8'192}, ttft::Architecture::stacked)};
    std::ostringstream output;
    output.imbue(std::locale(std::locale::classic(), new DecimalComma));
    output.precision(2);
    ttft::write_report(output, rows);
    const auto markdown = output.str();
    test::check(markdown.starts_with("| Prompt | Architecture |"));
    test::check(markdown.find("NVMe% | PCIe% | GPU% | CPU%") != std::string::npos);
    test::check(markdown.find("| 65536 | stacked | 40960 |") != std::string::npos);
    test::check(std::count(markdown.begin(), markdown.end(), '\n') == 5);
    test::check(output.precision() == 2);
    output.str({});
    ttft::write_report(output, rows, ttft::Format::csv);
    std::istringstream csv(output.str());
    std::string line;
    test::check(static_cast<bool>(std::getline(csv, line)));
    test::check(line.starts_with("prompt_tokens,architecture,executed_tokens,ttft_ms,tok_s,"));
    for (const auto& row : rows) {
        test::check(static_cast<bool>(std::getline(csv, line)));
        test::check(std::count(line.begin(), line.end(), ',') == 15);
        std::istringstream fields(line);
        std::string field;
        std::getline(fields, field, ',');
        test::check(field == std::to_string(row.prompt_tokens));
        std::getline(fields, field, ',');
        test::check(field == ttft::name(row.architecture));
        std::getline(fields, field, ',');
        test::check(field == std::to_string(row.executed_tokens));
        std::getline(fields, field, ',');
        double latency = 0;
        const auto parsed = std::from_chars(field.data(), field.data() + field.size(), latency);
        test::check(parsed.ec == std::errc{} && parsed.ptr == field.data() + field.size());
        test::check(latency == row.ttft_ms);
    }
    test::check(!std::getline(csv, line));
    test::rejects([&] { ttft::write_report(output, rows, static_cast<ttft::Format>(-1)); });
    test::rejects([] { (void)ttft::name(static_cast<ttft::Architecture>(-1)); });
}
