#include "support.hpp"

#include <algorithm>
#include <string_view>

using namespace tdml;
using test::check;

int main() {
    // Fixed roots and chained hashes computed independently from the wire specification.
    struct Vector { std::size_t count; std::string_view root, manifest; };
    constexpr Vector cases[] = {
        {0, "4322fd2bc0a137d1375b37b3b2e2b4715b3d3dd7ca9682438d4fea0f8437fad3",
            "f33ea47a86024b1bba4c06bcc4f10f84e87c675ff1d9e8e98797b22a97389e9b"},
        {1, "8ca935e761651341a85c85b94cf053b98de90b3c998767a9b03f5036682c943c",
            "73ae5bc8b2bb7c5456dde1032c33d324874afa135070ff5963161029d682023d"},
        {2, "b33a1790938e24e482c01aebaad8b8a08702ac19ffdf6a24e303b485db09254b",
            "b632efc1bcfc2e4e61e4febff43f27f2d95ab2d3265e74e425c78074dfa7e06d"},
        {3, "e00b2af35fe340baa63e1b1ee4d504393781422f3c306d86deafc871368239d4",
            "3d56c46b60984aa8cb035ad3dfa98720e002888084a70443533693784aeb51f3"},
        {5, "91b1f495d3cb66d448691c1535c70921e194ae398fcdd0563b8c415a45ad5715",
            "24b419d3ddbe45ac76b6373a4287fc5baf6154c9db2711ea4c99ce313254b130"},
        {8, "a5f5d45ef757bec83528084adc2665e61889f4b54fe4a4d20fe6bf6cf9e747e7",
            "7e4e6c1a23235b4d225db13576cd82f1a799b8a904f9dfae7247f56aa26c8925"},
        {9, "52985dbd0a6e2547814013010111a80dd0e2868dee2146337d562ee6f451b245",
            "95a1e8e954239c36388d7367337f2f4bfd53f27e4d3da38580c4bd49eaeb5e2a"}};

    ManifestLedger ordered, reversed;
    for (const auto& [count, root, manifest] : cases) {
        auto records = test::records(count);
        const auto& entry = ordered.append(records);
        std::reverse(records.begin(), records.end());
        const auto& other = reversed.append(records);
        check(to_hex(entry.dataset_merkle_root()) == root);
        check(to_hex(entry.manifest_sha256()) == manifest);
        check(entry.manifest_sha256() == other.manifest_sha256());
    }
    check(to_json(ordered) == to_json(reversed));
    check(to_ndjson(ordered) == to_ndjson(reversed));
    check(from_json(to_json(ordered)).verify(reversed.head_sha256()));
    check(from_ndjson(to_ndjson(reversed)).verify(ordered.head_sha256()));
}
