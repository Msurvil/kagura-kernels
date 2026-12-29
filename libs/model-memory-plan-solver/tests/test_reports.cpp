#include "support.hpp"
#include "mem_plan/report.hpp"

#include <locale>
#include <string>

namespace test {
struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};
} // namespace test

int main() {
    using namespace mem_plan;
    auto p = test::fixture();
    auto a = mem_plan::solve(p);
    const auto json = mem_plan::to_json(a);
    const auto markdown = mem_plan::to_markdown(a);
    CHECK(json.starts_with("{\"feasible\":true,\"context_tokens\":257,"));
    CHECK(json.ends_with("}]}"));
    CHECK(json.find("\"kv_pages\":51,") != std::string::npos);
    CHECK(json.find("\"weights\":\"1.5-bit\",\"tail\":\"1.5-bit\"") != std::string::npos);
    CHECK(json.find("\"weighted_kl\":0.4") != std::string::npos);
    CHECK(markdown.find("Tier 2.5") != std::string::npos);
    CHECK(markdown.find("W weights") != std::string::npos);
    CHECK(markdown.find("]`") - markdown.find("`[") == 54);
    const auto previous = std::locale::global(std::locale(std::locale::classic(), new test::Comma));
    CHECK(json == mem_plan::to_json(mem_plan::solve(p)));
    CHECK(markdown == mem_plan::to_markdown(mem_plan::solve(p)));
    std::locale::global(previous);

    p.hardware.vram_total--;
    p.hardware.ram_total -= 8 * MiB;
    const auto failed = mem_plan::solve(p);
    const auto report = mem_plan::to_json(failed);
    CHECK(report.ends_with("\"shortfall_mib\":{\"vram\":0.00000095367431640625,\"ram\":2,\"pinned\":0,\"nvme\":0}}"));
    CHECK(report.find("\"layers\"") == std::string::npos);
    CHECK(mem_plan::to_markdown(failed).find("0.00000095367431640625 | 2") != std::string::npos);
}
