#include "support.hpp"

#include <bit>
#include <string_view>

using namespace tdml;
using test::check;

namespace {

template<class Decode>
std::size_t check_every_byte(std::string data, Decode decode, bool exhaustive) {
    std::size_t checked = 0;
    for (auto& byte : data) {
        const auto original = std::bit_cast<unsigned char>(byte);
        for (unsigned mask = 1; mask <= 255; ++mask) {
            if (!exhaustive && !std::has_single_bit(mask)) continue;
            byte = std::bit_cast<char>(static_cast<unsigned char>(original ^ mask));
            test::rejects([&] { (void)decode(data); });
            ++checked;
        }
        byte = std::bit_cast<char>(original);
    }
    return checked;
}

} // namespace

int main(int argc, char** argv) {
    const bool exhaustive = argc == 2 && std::string_view(argv[1]) == "--exhaustive";
    check(argc == 1 || exhaustive);
    ManifestLedger ledger;
    auto input = test::records(1);
    ledger.append(input);
    input.front().quality_tier = "rejected";
    ledger.append(input);
    input.push_back(test::shard(1));
    ledger.append(input);

    const auto head = ledger.head_sha256();
    check(ledger.verify(head));
    const auto lines = to_ndjson(ledger);
    const auto json = to_json(ledger);
    const auto checked = check_every_byte(lines, from_ndjson, exhaustive)
                       + check_every_byte(json, from_json, exhaustive);
    check(checked == (lines.size() + json.size()) * (exhaustive ? 255 : 8));
    std::cout << checked << " single-byte changes rejected\n";

    // Simulate corruption of non-const backing storage behind the read-only API.
    for (std::size_t version = 1; version <= ledger.size(); ++version) {
        const auto& snapshot = ledger.at(version);
        auto& record = const_cast<Shard&>(snapshot.shards().front());
        record.byte_size ^= 1;
        check(!ledger.verify());
        record.byte_size ^= 1;
        for (const Digest* field : {&snapshot.prev_manifest_sha256(),
                                    &snapshot.dataset_merkle_root(), &snapshot.manifest_sha256()}) {
            auto& digest = const_cast<Digest&>(*field);
            digest[0] ^= 1;
            check(!ledger.verify());
            digest[0] ^= 1;
        }
        check(ledger.verify(head));
    }

    const auto split = lines.find('\n') + 1;
    const auto prefix = lines.substr(0, split);
    const auto truncated = from_ndjson(prefix);
    check(truncated.verify() && !truncated.verify(head));
    test::rejects([&] { (void)from_ndjson(lines.substr(split)); });
    test::rejects([&] { (void)from_ndjson(prefix + lines); });

    ManifestLedger replacement;
    auto first = test::records(1);
    first[0].source_tag = "set-B";
    replacement.append(first);
    test::rejects([&] { (void)from_ndjson(to_ndjson(replacement) + lines.substr(split)); });
    replacement.append(ledger.at(2).shards());
    replacement.append(ledger.at(3).shards());
    check(replacement.at(3).dataset_merkle_root() == ledger.at(3).dataset_merkle_root());
    check(replacement.verify() && !replacement.verify(head));
}
