#include "support.hpp"

#include <algorithm>
#include <string_view>

using namespace tdml;
using test::check;

namespace {

std::string replace(std::string input, std::string_view old, std::string_view value) {
    const auto index = input.find(old);
    check(index != std::string::npos);
    input.replace(index, old.size(), value);
    return input;
}

} // namespace

int main() {
    ManifestLedger ledger;
    check(to_json(ledger) == "[]" && to_ndjson(ledger).empty());
    check(from_json("[]").size() == 0 && from_ndjson("").size() == 0);
    auto records = test::records(3);
    const auto one = shard_to_json(records[0]);
    check(one == "{\"shard_id\":\"id-0\",\"path_rel\":\"train/0.bin\",\"byte_size\":1000,"
                 "\"record_count\":0,\"sha256\":\"5feceb66ffc86f38d952786c6d696c79c2dbc239dd4e91b46729d73a27fb57e9\","
                 "\"quality_tier\":\"gold\",\"source_tag\":\"set-A\",\"created_utc\":\"2024-02-29T12:34:56Z\"}");
    const auto two = shard_to_json(records[1]);
    records[2].source_tag = "a\\b\"c / \xf0\x9f\x90\x9d";
    check(shard_from_json(shard_to_json(records[2])) == records[2]);
    ledger.append(records);
    ledger.append({});
    ledger.append(records);
    const auto json = to_json(ledger);
    const auto lines = to_ndjson(ledger);
    check(std::count(lines.begin(), lines.end(), '\n') == 3 && lines.back() == '\n');
    check(to_ndjson(from_json(json)) == lines);
    check(to_json(from_ndjson(lines)) == json);
    check(from_json(json).at(1).shards()[2] == records[2]);

    for (const char* value : {"-1", "+1", "01", "18446744073709551616", "3.0",
                              "1e2", "null", "\"1\"", " 1", "", "0x10"}) {
        test::rejects([&] { (void)shard_from_json(replace(one, "1000", value)); });
    }
    for (const char* value : {"\\u0061", "\\/", "\\q", "\\n", "\\", "\t", "\xff", ""}) {
        test::rejects([&] { (void)shard_from_json(replace(one, "gold", value)); });
    }
    test::rejects([&] { (void)shard_from_json(replace(one, "5fec", "5Fec")); });
    test::rejects([&] { (void)shard_from_json(replace(one, "5fec", "fec")); });
    test::rejects([&] { (void)shard_from_json(replace(one, "shard_id", "path_rel")); });
    test::rejects([&] { (void)shard_from_json(replace(one, "}", ",\"extra\":0}")); });
    test::rejects([&] { (void)shard_from_json(replace(one, "}", ",\"source_tag\":\"x\"}")); });
    test::rejects([&] { (void)shard_from_json(replace(one, "train/", "../")); });
    test::rejects([&] { (void)shard_from_json(one + " "); });
    for (std::size_t i = 0; i < one.size(); ++i) {
        test::rejects([&] { (void)shard_from_json(std::string_view(one).substr(0, i)); });
    }
    for (const char* bad : {"", "\n", "[ ]", "[,]", "[{}]", "{}","null", "[]x", "[][]"}) {
        test::rejects([&] { (void)from_json(bad); });
    }
    test::rejects([&] { (void)from_json(replace(json, one + "," + two, two + "," + one)); });
    test::rejects([&] { (void)from_json(replace(json, two, one)); });
    test::rejects([&] { (void)from_json(replace(json, "\"format\":1", "\"format\":2")); });
    test::rejects([&] { (void)from_json(json.substr(0, json.size() - 1)); });
    test::rejects([&] { (void)from_ndjson(lines + "\n"); });
    test::rejects([&] { (void)from_ndjson(replace(lines, "\n", "\r\n")); });
    test::rejects([&] { (void)from_ndjson(lines.substr(0, lines.size() - 1)); });
    test::rejects([&] { (void)from_ndjson(json); });
}
