#include "support.hpp"

namespace test {

using Frame = std::vector<kvextend::Byte>;

void put32(Frame& data, std::size_t offset, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
        data.at(offset + i) = static_cast<kvextend::Byte>(value >> (8 * i));
    }
}

void reject_resealed(Frame data, const kvextend::Checkpoint* base) {
    const auto body = std::span(data).first(data.size() - 4);
    test::put32(data, body.size(), kvextend::crc32c(body));
    test::rejects([&] { (void)kvextend::decode(data, base); });
}

void mutations(const Frame& frame, const kvextend::Checkpoint* base) {
    for (std::size_t n = 0; n < frame.size(); ++n) {
        test::rejects([&] { (void)kvextend::decode(std::span(frame).first(n), base); });
        for (unsigned bit = 0; bit < 8; ++bit) {
            auto changed = frame;
            changed[n] ^= static_cast<kvextend::Byte>(1u << bit);
            test::rejects([&] { (void)kvextend::decode(changed, base); });
        }
    }
    auto padded = frame;
    padded.insert(padded.end() - 4, 0);
    test::reject_resealed(padded, base);
    for (auto offset : {0u, 4u, 16u, 20u, 24u, 28u, 32u}) {
        for (auto value : {0u, 0xffffffffu}) {
            auto changed = frame;
            test::put32(changed, offset, value);
            if (changed != frame) {
                test::reject_resealed(changed, base);
            }
        }
    }
}

} // namespace test

int main() {
    using kvextend::Checkpoint;
    using kvextend::Prefix;
    const std::array<kvextend::Token, 9> old{1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto next = old;
    next[7] = 10;
    const Checkpoint base{99, Prefix(old, {2, 2})};
    const Checkpoint current{99, Prefix(next, {2, 2}), {42, 0}};
    const auto snapshot = kvextend::encode(current);
    const auto delta = kvextend::encode(current, &base);
    test::mutations(snapshot, nullptr);
    test::mutations(delta, &base);
    test::rejects([&] { (void)kvextend::decode(delta); });
    test::rejects([&] { (void)kvextend::decode(snapshot, &base); });

    const Checkpoint wrong_id{98, base.prefix};
    const Checkpoint wrong_layout{99, Prefix(old, {2, 3})};
    for (const auto* wrong : {&wrong_id, &wrong_layout}) {
        test::rejects([&] { (void)kvextend::encode(current, wrong); });
        test::rejects([&] { (void)kvextend::decode(delta, wrong); });
    }
    // Even a change outside the retained prefix must fail the base binding.
    test::rejects([&] { (void)kvextend::decode(delta, &current); });

    // Alter the token digest, base digest, block table, checkpoint table or suffix.
    for (auto offset : {36u, 68u, 100u, 140u, 204u}) {
        auto changed = delta;
        changed.at(offset) ^= 1;
        test::reject_resealed(changed, &base);
    }

    // A shorter reuse claim plus a redundant delta token would reconstruct
    // the same history. Require the unique longest-prefix encoding.
    auto redundant = delta;
    test::put32(redundant, 28, 6);
    redundant.insert(redundant.begin() + 204, {7, 0, 0, 0});
    test::reject_resealed(redundant, &base);
}
