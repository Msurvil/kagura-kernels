#include "support.hpp"

#include <numeric>

int main() {
    using namespace tk64;
    std::vector<Top64> records;
    auto row = test::sample();
    row.vocab_size = UINT32_MAX;
    std::iota(row.ids.begin(), row.ids.end(), 0u);
    records.push_back(row);
    // Every absolute bit width from six to 32, with both delta signs.
    for (unsigned width = 6; width <= 32; ++width) {
        auto r = row;
        if (width > 6) r.ids[0] = (std::uint32_t{1} << (width - 1)) + 3;
        std::swap(r.ids[1], r.ids[47]);
        records.push_back(r);
        for (auto& id : r.ids) id = UINT32_MAX - id - 1;
        records.push_back(r);
    }
    for (std::uint32_t seed = 1; seed <= 141; ++seed) records.push_back(test::sample(seed));
    const auto file = test::encode(records);
    CHECK(file == test::encode(records));
    CHECK(file.substr(0, 4) == "TK64");
    CHECK(file.size() < 270 * records.size());
    const auto buffer = test::bytes(file);
    Top64Reader reader(buffer);
    CHECK(reader.size() == records.size());
    CHECK(reader.at(0).bytes()[24] == std::byte{0x82});
    for (std::size_t i = records.size(); i-- > 0;) {
        const auto view = reader.at(i);
        CHECK(view.bytes().data() >= buffer.data());
        CHECK(view.bytes().data() + view.bytes().size() <= buffer.data() + buffer.size());
        CHECK(view.logsumexp() == records[i].logsumexp);
        CHECK(view.p_tail() == records[i].p_tail);
        test::compare(records[i], view.decode());
    }
    test::throws<std::out_of_range>([&] { (void)reader.at(reader.size()); });
    test::throws<std::out_of_range>([&] { (void)reader.read(SIZE_MAX); });

    // With zero scores and consecutive IDs, every 2-bit code after ID 0 is 2.
    std::array<float, k> zeros{};
    auto flat = extract_top64(zeros);
    const auto encoded = test::encode({&flat, 1});
    Top64Reader one(test::bytes(encoded));
    auto packed = one.at(0).bytes();
    CHECK(packed.size() == 104);
    CHECK(packed[25] == std::byte{0xa8});
    for (std::size_t i = 26; i < 41; ++i) CHECK(packed[i] == std::byte{0xaa});
    for (auto b : packed.subspan(41)) CHECK(b == std::byte{0});
    test::compare(flat, one.read(0));
}
