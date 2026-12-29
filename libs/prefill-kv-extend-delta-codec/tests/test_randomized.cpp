#include "support.hpp"

#include <random>
#include <ranges>

namespace test {

using kvextend::Token;

void verify(const kvextend::Match& result, std::span<const Token> old,
            std::span<const Token> request, std::size_t width) {
    const auto [left, right] = std::mismatch(old.begin(), old.end(), request.begin(), request.end());
    const auto k = static_cast<std::size_t>(left - old.begin());
    const auto blocks = old.size() / width + (old.size() % width != 0);
    using enum kvextend::ReuseKind;
    const auto kind = std::ranges::equal(old, request) ? ExactHit :
                      k == 0 ? ColdMiss : left == old.end() ? PureExtend : MidEditFork;
    const kvextend::BlockRange range{left == old.end() ? blocks : k / width, blocks};
    CHECK(result.kind == kind);
    CHECK(result.invalidated == range);
    CHECK(result.reused_tokens == k);
    CHECK(result.divergence_index() == k);
    CHECK(std::ranges::equal(result.delta_tokens, std::ranges::subrange(right, request.end())));
}

} // namespace test

int main() {
    using kvextend::Token;
    std::mt19937 random(0xa7834u);
    const auto next = [&random]() { return static_cast<Token>(random()); };
    for (std::uint32_t session = 0; session < 1500; ++session) {
        const kvextend::Layout layout{1u + next() % 129, 1u + next() % 10};
        std::vector<Token> old(1 + next() % 1024);
        std::generate(old.begin(), old.end(), next);
        kvextend::Prefix cached(old, layout);
        for (unsigned turn = 0; turn < 16; ++turn) {
            auto request = old;
            const auto k = old.empty() ? 0 : next() % old.size();
            switch ((session + turn) % 4) {
            case 0: // append a message
                request.resize(old.size() + 1 + next() % 128);
                std::generate(request.begin() + old.size(), request.end(), next);
                break;
            case 1: // edit one bit, preserving everything that follows
                if (request.empty()) {
                    request.push_back(next());
                } else {
                    request[k] ^= Token{1} << (next() % 32);
                }
                break;
            case 2: // truncate, including to zero
                request.resize(k);
                break;
            case 3: // replace the suffix with a different continuation
                request.resize(k + 1 + next() % 256);
                std::generate(request.begin() + k, request.end(), next);
                break;
            }

            const kvextend::Prefix indexed(request, layout);
            test::verify(cached.match(request), old, request, layout.block_tokens);
            test::verify(cached.match(indexed), old, request, layout.block_tokens);
            if ((session + turn) % 19 == 0) {
                const kvextend::Checkpoint base{session, cached};
                const kvextend::Checkpoint target{session, indexed, {0, static_cast<kvextend::Byte>(turn)}};
                const auto bytes = kvextend::encode(target, &base);
                const auto decoded = kvextend::decode(bytes, &base);
                test::same_prefix(indexed, decoded.checkpoint.prefix);
                CHECK(decoded.checkpoint.metadata == target.metadata);
                CHECK(std::ranges::equal(decoded.delta_tokens(), cached.match(request).delta_tokens));
            }
            test::verify(cached.extend(request), old, request, layout.block_tokens);
            test::same_prefix(cached, indexed);
            CHECK(cached.match(request).kind == kvextend::ReuseKind::ExactHit);
            old.swap(request);
        }
    }
    std::puts("24,000 deterministic multi-turn comparisons passed");
}
