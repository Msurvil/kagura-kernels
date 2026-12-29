#include "test_common.hpp"

int main() {
    using namespace prefill;
    const std::string digits = "123456789";
    CHECK(crc32c(std::as_bytes(std::span(digits))) == 0xE3069283u);
    CHECK(crc32c({}) == 0);
    test::TempSlab temp;
    RadixPrefixCache cache({4, 4, temp.path});
    const test::Key original{11, 22, 33, 44};
    const test::Key replacement{55, 66, 77, 88};
    cache.insert(original);
    cache.insert(replacement);
    auto plan = cache.match_and_plan_restore(original);
    std::array<std::byte, 16> bytes{};
    CHECK(cache.restore(original, plan, bytes) == Match{0, 4, 0});
    {
        std::fstream file(temp.path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(2 * sizeof(Token));
        file.put(static_cast<char>(0x7F));
        file.flush();
        CHECK(file.good());
    }
    test::check_restore(cache, Tokens(original).first(2));
    test::throws<CorruptionError>([&] { cache.restore(original, plan, bytes); });
    test::throws<CorruptionError>([&] { cache.promote(original); });
    CHECK(cache.residency(original) == Residency::OnDisk);
    CHECK(cache.residency(replacement) == Residency::InRam);
    CHECK(cache.stats().promoted_pages == 0);
    CHECK(cache.stats().pinned_disk_pages == 0);
    CHECK(cache.check_invariants());
    std::filesystem::resize_file(temp.path, 1);
    test::throws<CorruptionError>([&] { cache.restore(Tokens(original).first(1), bytes); });
    CHECK(cache.check_invariants());
}
