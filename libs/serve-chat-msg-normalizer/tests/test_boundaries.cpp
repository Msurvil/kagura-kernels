#include "check.hpp"

#include <limits>

namespace test {
std::size_t zero(std::string_view) { return 0; }
std::size_t maximum(std::string_view) { return std::numeric_limits<std::size_t>::max(); }
} // namespace test

int main() {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    const auto empty = truncator.truncate(renderer.render(normalizer.normalize({})), {0});
    CHECK(empty.status());
    CHECK(empty.text().empty());
    CHECK(empty.total_tokens() == 0);

    const Message invalid[] = {{Role::User, "a", "bad"}, {Role::Assistant, "b", {}, 1},
                               Message::image("", 10), {static_cast<Role>(999), "unknown"}};
    for (const auto& item : invalid) {
        const auto bad = normalizer.normalize({&item, 1});
        CHECK(bad.status().error == cn::Error::InvalidMessage);
        test::expect_error(truncator.truncate(renderer.render(bad), {maximum}), cn::Error::InvalidMessage);
    }
    const Message single[] = {{Role::System, "rules"}};
    const auto history = normalizer.normalize(single);
    test::expect_error(renderer.render(history, {cn::Format::ChatML, nullptr}), cn::Error::InvalidOptions);
    test::expect_error(renderer.render(history, {static_cast<cn::Format>(100)}), cn::Error::InvalidOptions);
    const auto exact = renderer.render(history, {cn::Format::ChatML, test::maximum});
    CHECK(exact.total_tokens() == maximum);
    CHECK(truncator.truncate(exact, {maximum}).total_tokens() == maximum);
    test::expect_error(truncator.truncate(exact, {maximum - 1}), cn::Error::SystemTooLarge);
    test::expect_error(truncator.truncate(exact, {0, static_cast<cn::Strategy>(100)}), cn::Error::InvalidOptions);

    const Message image[] = {Message::image("id", maximum)};
    const auto vision = normalizer.normalize(image);
    test::expect_error(renderer.render(vision), cn::Error::TokenOverflow);
    const auto huge = renderer.render(vision, {cn::Format::ChatML, test::zero});
    CHECK(huge.status());
    CHECK(huge.total_tokens() == maximum);
    const auto removed = truncator.truncate(huge, {maximum - 1, cn::Strategy::SlidingSummaryWindow, maximum});
    CHECK(removed.status());
    CHECK(removed.messages().empty());

    const Message pair[] = {{Role::User, "a"}, {Role::Assistant, "b"}};
    const auto overflow = renderer.render(normalizer.normalize(pair), {cn::Format::RoleTags, test::maximum});
    test::expect_error(overflow, cn::Error::TokenOverflow);
    CHECK(overflow.status().index == 1);

    // Even a zero-token exchange must be removed as a whole when advancing the cutoff.
    const Message zeros[] = {{Role::System, "free"}, {Role::User, "free"}, {Role::Assistant, "free"},
                             Message::image("one", 1), {Role::Assistant, "free"}, {Role::User, "new"}};
    const auto zero = renderer.render(normalizer.normalize(zeros), {cn::Format::RoleTags, test::zero});
    const auto cut = truncator.truncate(zero, {0});
    CHECK(cut.status());
    CHECK(cut.total_tokens() == 0);
    CHECK(cut.messages().size() == 2);
    CHECK(cut.omitted_exchanges() == 2);
    test::verify_offsets(cut);
}
