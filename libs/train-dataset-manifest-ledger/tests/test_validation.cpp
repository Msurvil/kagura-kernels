#include "support.hpp"

#include <limits>

using namespace tdml;
using test::check;

int main() {
    auto s = test::shard(0);
    check(valid_shard(s));
    check(!valid_shard(Shard{}));
    const auto invalid = [&] {
        check(!valid_shard(s));
        test::rejects([&] { (void)shard_to_json(s); });
        test::rejects([&] { ManifestLedger ledger; ledger.append(std::span{&s, 1}); });
        s = test::shard(0);
    };
    for (const auto field : {&Shard::shard_id, &Shard::path_rel, &Shard::quality_tier,
                             &Shard::source_tag, &Shard::created_utc}) {
        (s.*field).clear();
        invalid();
        (s.*field).push_back('\0');
        invalid();
    }
    for (const char* path : {"/train", "./train", "a/../b", "a/./b", "a//b", "a/",
                             ".", "..", "D:train", "D:/train", "a\\b", "\\\\server"}) {
        s.path_rel = path;
        invalid();
    }
    for (const char* time : {"2023-02-29T00:00:00Z", "1900-02-29T00:00:00Z",
                             "2001-04-31T00:00:00Z", "0000-01-01T00:00:00Z",
                             "2020-13-02T10:00:00Z", "2020-10-00T10:00:00Z",
                             "2020-12-01T24:00:00Z", "2020-12-01T00:60:00Z",
                             "2020-12-01T00:00:60Z", "2020-12-01 00:00:00Z",
                             "2020-12-01T00:00:00", "2020-1x-01T00:00:00Z"}) {
        s.created_utc = time;
        invalid();
    }
    for (const char* text : {"\n", "\r", "\x1f", "\x7f", "\x80", "\xc2\x80", "\xc1\x80",
                             "\xe0\x9f\x80", "\xed\xa0\x80", "\xe2\x82", "\xe2\x40\xa0",
                             "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80"}) {
        s.shard_id = text;
        invalid();
    }
    s.path_rel = ".data/../file";
    invalid();
    s.path_rel = ".data/.../file";
    s.shard_id = "\xc2\xa0\xe0\xa0\x80\xed\x9f\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf";
    s.created_utc = "2000-02-29T23:59:59Z";
    s.byte_size = std::numeric_limits<std::uint64_t>::max();
    s.record_count = s.byte_size;
    check(valid_shard(s) && shard_from_json(shard_to_json(s)) == s);
    s.created_utc = "9999-12-31T23:59:59Z";
    check(valid_shard(s));
    s.created_utc = "0001-01-01T00:00:00Z";
    check(valid_shard(s));

    auto pair = test::records(2);
    pair[0].shard_id = "\xc3\xa9";
    pair[1].shard_id = "z";
    const MerkleTree sorted(pair);
    check(sorted.shards().front().shard_id == "z");
}
