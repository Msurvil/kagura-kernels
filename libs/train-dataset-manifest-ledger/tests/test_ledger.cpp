#include "support.hpp"

#include <limits>
#include <type_traits>
#include <utility>

using namespace tdml;
using test::check;

static_assert(std::is_same_v<decltype(std::declval<ManifestLedger&>().at(1)), const Snapshot&>);
static_assert(std::is_same_v<decltype(std::declval<Snapshot&>().shards()[0]), const Shard&>);

int main() {
    ManifestLedger ledger;
    check(ledger.size() == 0 && ledger.verify(Digest{}));
    check(ledger.find({}) == nullptr);
    test::rejects<std::out_of_range>([&] { (void)ledger.at(0); });
    test::rejects<std::out_of_range>([&] { (void)ledger.at(1); });

    auto records = test::records(5);
    const auto& first = ledger.append(records);
    check(first.version() == 1 && first.prev_manifest_sha256() == Digest{});
    const auto original = first.manifest_sha256();
    records[0].record_count += 10;
    records[1].quality_tier = "silver";
    records[2].source_tag = "revised";
    records[2].quality_tier = "held";
    records[3] = test::shard(5);
    const auto& second = ledger.append(records);
    check(first.shards()[0] == test::shard(0));
    check(ledger.find(original) == &first);
    check(ledger.head_sha256() == second.manifest_sha256());
    check(second.prev_manifest_sha256() == original);
    check(second.dataset_merkle_root() != first.dataset_merkle_root());
    check(ledger.verify() && !ledger.verify(original));

    using enum ChangeKind;
    const std::vector<ShardChange> expected{
        {"id-0", Modified, "gold", "gold"}, {"id-1", TierChanged, "gold", "silver"},
        {"id-2", Modified, "gold", "held"}, {"id-2", TierChanged, "gold", "held"},
        {"id-3", Removed, "gold", ""}, {"id-5", Added, "", "gold"}};
    check(ledger.diff(1, 2) == expected);
    const auto backwards = ledger.diff(2, 1);
    check(backwards[1] == ShardChange{"id-1", TierChanged, "silver", "gold"});
    check(backwards[4].kind == Added && backwards[5].kind == Removed);
    check(ledger.diff(1, 1).empty());

    const auto& third = ledger.append(second.shards());
    check(third.dataset_merkle_root() == second.dataset_merkle_root());
    check(third.manifest_sha256() != second.manifest_sha256());
    check(ledger.diff(2, 3).empty());
    check(ledger.ancestors(1).empty());
    check(ledger.ancestors(3) == std::vector<Digest>{second.manifest_sha256(), original});
    check(ledger.is_ancestor(1, 3));
    check(!ledger.is_ancestor(2, 2) && !ledger.is_ancestor(3, 1));

    records.push_back(records.front());
    test::rejects([&] { ledger.append(records); });
    check(ledger.size() == 3 && ledger.verify(third.manifest_sha256()));
    test::rejects<std::out_of_range>([&] { (void)ledger.diff(1, 4); });
    test::rejects<std::out_of_range>([&] { (void)ledger.is_ancestor(0, 1); });
    test::rejects<std::out_of_range>([&] {
        (void)ledger.ancestors(std::numeric_limits<std::uint64_t>::max());
    });

    for (int i = 0; i < 256; ++i) ledger.append({});
    check(ledger.diff(1, 4).size() == 5 && ledger.diff(4, 1).size() == 5);
    check(ledger.find(original) == &first && first.manifest_sha256() == original);
    check(ledger.ancestors(259).back() == original && ledger.verify());
}
