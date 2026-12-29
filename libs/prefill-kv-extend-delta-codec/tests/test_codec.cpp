#include "support.hpp"

#include <numeric>

namespace test {

void round_trip(const kvextend::Checkpoint& target, const kvextend::Checkpoint* base = nullptr) {
    const auto bytes = kvextend::encode(target, base);
    auto decoded = kvextend::decode(bytes, base);
    const auto k = base ? base->prefix.match(target.prefix).reused_tokens : 0;
    CHECK(decoded.reused_tokens == k);
    CHECK(std::ranges::equal(decoded.delta_tokens(), target.prefix.tokens().subspan(k)));
    CHECK(decoded.checkpoint.session_id == target.session_id);
    CHECK(decoded.checkpoint.metadata == target.metadata);
    test::same_prefix(decoded.checkpoint.prefix, target.prefix);
    CHECK(kvextend::encode(decoded.checkpoint, base) == bytes);
    CHECK(bytes.size() == 72 + (base ? 32 : 0) + 8 * target.prefix.block_hashes().size()
                         + 32 * target.prefix.checkpoints().size() + 4 * (target.prefix.tokens().size() - k)
                         + target.metadata.size());
}

} // namespace test

int main() {
    using kvextend::Checkpoint;
    using kvextend::Prefix;
    using kvextend::Token;

    const std::array<Token, 3> tokens{0x12345678u, 0u, 0xffffffffu};
    const Checkpoint fixed{0x1234567890abcdefull, Prefix(tokens, {2, 1}), {0, 255}};
    const auto golden = test::hex(
        "4b56443100000000efcdab90785634120200000001000000030000000000000002000000"
        "b977e8ba4baafde1377f53c1183f730a0886d24cf079c8bc1869457082541a5a"
        "7d43940ba9b13eda2b0a80640fbd8145"
        "dfb06038e969e07446791ffacd706b77bdc78610a488eddee1e6998b6c3e75cf"
        "7856341200000000ffffffff00fff36bcb05");
    CHECK(kvextend::encode(fixed) == golden);
    test::same_prefix(kvextend::decode(golden).checkpoint.prefix, fixed.prefix);
    test::round_trip(fixed);
    const Checkpoint empty{0, Prefix{}};
    test::round_trip(empty);
    test::round_trip(empty, &empty);

    std::vector<Token> history(32767);
    std::iota(history.begin(), history.end(), 0u);
    const Checkpoint initial{0, Prefix(history), {1, 2, 0}};
    auto base = kvextend::decode(kvextend::encode(initial)).checkpoint;
    test::round_trip(initial, &base);
    test::round_trip(empty, &base);
    test::round_trip(initial, &empty);

    for (int turn = 0; turn < 5; ++turn) {
        history.push_back(123456u);
        if (turn == 1) {
            history[32019] = 42;
        } else if (turn == 2) {
            history.resize(31741);
        } else if (turn == 3) {
            history[0] = 999;
        }
        const Checkpoint current{0, Prefix(history), {static_cast<kvextend::Byte>(turn)}};
        test::round_trip(current, &base);
        const auto delta = kvextend::encode(current, &base);
        if (turn == 0) {
            CHECK(delta.size() < kvextend::encode(current).size() / 20);
        }
        base = kvextend::decode(delta, &base).checkpoint;
    }
    history.push_back(42);
    CHECK(base.prefix.extend(history).kind == kvextend::ReuseKind::PureExtend);
    test::same_prefix(base.prefix, Prefix(history));
}
