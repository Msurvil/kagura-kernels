#include "check.hpp"
#include "mxfp4/manifest.hpp"

using namespace mxfp4;

int main() {
    const std::vector<ExpertKey> keys{{4294967295u, 2}, {0, 4}};
    const std::string json = R"([{"layer":0,"expert_id":4,"tier":"MXFP4"},{"layer":4294967295,"expert_id":2,"tier":"MXFP4"}])";
    const std::string csv = "layer,expert_id,tier\n0,4,MXFP4\n4294967295,2,MXFP4\n";
    CHECK(export_manifest(keys, Format::json) == json);
    CHECK(export_manifest(keys, Format::csv) == csv);
    CHECK(export_manifest(import_manifest(json, Format::json), Format::csv) == csv);
    CHECK(export_manifest(import_manifest(csv, Format::csv), Format::json) == json);
    const auto formatted = R"( [ { "expert_id" : 4, "tier" : "MXFP4", "layer" : 0 } ] )";
    const auto windows = "layer,expert_id,tier\r\n0,4,MXFP4";
    CHECK(import_manifest(formatted, Format::json) == import_manifest(windows, Format::csv));
    const ExpertKey duplicates[]{{1, 1}, {1, 1}};
    for (auto format : {Format::json, Format::csv}) {
        CHECK(import_manifest(export_manifest({}, format), format).empty());
        CHECK(test::throws([&] { (void)export_manifest(duplicates, format); }));
    }

    for (const auto invalid : {
        "", "[]x", "[,]", "[{}]", "[{\"layer\":0}]",
        R"([{"layer":1,"expert_id":0,"tier":"FP4"}])",
        R"([{"layer":1,"expert_id":0,"tier":"MXFP4",}])",
        R"([{"layer":1,"layer":2,"expert_id":0,"tier":"MXFP4"}])",
        R"([{"layer":1,"expert_id":0,"tier":"MXFP4"},])",
        R"([{"layer":1,"expert_id":0,"tier":"MXFP4"},{"layer":1,"expert_id":0,"tier":"MXFP4"}])",
        R"([{"layer":01,"expert_id":0,"tier":"MXFP4"}])",
        R"([{"layer":1.5,"expert_id":0,"tier":"MXFP4"}])"}) {
        CHECK(test::throws([&] { (void)import_manifest(invalid, Format::json); }));
    }
    for (const auto bad : {"-1,2,MXFP4", "0,2,COMPACT", "0,2,MXFP4\n0,2,MXFP4", "0,2,MXFP4,",
                           "4294967296,2,MXFP4", "0,+2,MXFP4", "1,2", "0,2,MXFP4\r"}) {
        const auto invalid = std::string("layer,expert_id,tier\n") + bad;
        CHECK(test::throws([&] { (void)import_manifest(invalid, Format::csv); }));
    }
    CHECK(test::throws([] { (void)import_manifest("x,y,t\n1,2,MXFP4", Format::csv); }));
}
