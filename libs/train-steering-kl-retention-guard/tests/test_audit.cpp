#include "support.hpp"

#include <retention_guard/audit.hpp>

int main() {
    const rg::ProbeSuite suite({binary("code|x\"\n\\"),
                                {"math", 2, {2, 1}, {0, 0}, {{0, 1}}}});
    const auto evaluations = suite.sweep(std::array{0.0, 1.0, 2000.0});
    const rg::Bounds b{0, 0.75, 0};
    const auto json = rg::audit_json(evaluations, b);
    const auto md = rg::audit_markdown(evaluations, b);
    CHECK(json.find("\"name\":\"code|x\\\"\\u000a\\\\\"") != std::string::npos);
    CHECK(json.find("\"decision\":\"rollback\"") != std::string::npos);
    CHECK(json.find("\"decision\":\"accept\"") != std::string::npos);
    CHECK(json.find("\"top1_margin\":-0.75") != std::string::npos);
    CHECK(json.find("\"retention_ok\":false") != std::string::npos);
    CHECK(json.find("\"perplexity_ratio\":null") != std::string::npos);
    CHECK(json.find("\"target_margin\":0") != std::string::npos);
    const auto offset = json.find("\"kl_margin\":-");
    CHECK(offset != std::string::npos);
    CHECK(std::stod(json.substr(offset + 12)) == -evaluations[1].summary.worst.kl);
    CHECK(md.find("code\\|x") != std::string::npos);
    CHECK(md.find("**FAIL**") != std::string::npos && md.find("**-0.75**") != std::string::npos);
    CHECK(md.find("ROLLBACK") != std::string::npos && md.find("overflow") != std::string::npos);
    CHECK(rg::audit_json({}, b).ends_with("\"evaluations\":[]}"));
    const auto result = rg::SafeScaleFinder({0.2, 0, 0.1}).find(suite, {2, 1e-9, 1});
    CHECK(result.status == rg::SearchStatus::iteration_limit);
    CHECK(rg::check(result.candidate.summary, result.bounds).accepted());
    CHECK(rg::audit_json(result).find("\"applied_alpha\":0,") != std::string::npos);
    CHECK(rg::audit_markdown(result).find("**ROLLBACK** (iteration_limit)") != std::string::npos);
}
