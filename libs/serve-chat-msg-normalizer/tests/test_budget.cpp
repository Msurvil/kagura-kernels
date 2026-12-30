#include "check.hpp"

int main() {
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    const Message input[] = {{Role::System, "rules"},
        {Role::User, "old"}, {Role::Assistant, "old answer"},
        {Role::User, "look"}, Message::image("ref", 300), {Role::Assistant, "checking"},
        Message::call("1", "left"), Message::call("2", "right"),
        Message::result("2", "r"), Message::result("1", "l"),
        {Role::Assistant, "again"}, Message::call("3", "join"), Message::result("3", "3"),
        {Role::Assistant, "done"}, {Role::User, "latest"}};
    const auto full = renderer.render(normalizer.normalize(input));
    CHECK(full.status());
    const auto entries = full.messages();
    CHECK(entries.size() == 15);
    const auto system = entries[0].tokens;
    const auto recent = system + entries.back().tokens;
    const auto with_tools = full.total_tokens() - entries[1].tokens - entries[2].tokens;

    for (std::size_t limit = 0; limit <= full.total_tokens() + 1; ++limit) {
        const auto cut = truncator.truncate(full, {limit});
        CHECK(cut.total_tokens() <= limit);
        if (limit < system) {
            test::expect_error(cut, cn::Error::SystemTooLarge);
            continue;
        }
        CHECK(cut.status());
        CHECK(!cut.summarized());
        test::verify_offsets(cut);
        const auto omitted = limit < recent ? 3U : limit < with_tools ? 2U :
                             limit < full.total_tokens() ? 1U : 0U;
        CHECK(cut.omitted_exchanges() == omitted);
        CHECK(cut.messages().size() == (omitted == 3 ? 1 : omitted == 2 ? 2 : omitted == 1 ? 13 : 15));
        CHECK(test::fragment(cut, 0) == test::fragment(full, 0));
        for (std::size_t i = 1; i < cut.messages().size(); ++i) {
            const auto source = i + entries.size() - cut.messages().size();
            CHECK(test::same(cut.messages()[i].message, entries[source].message));
            CHECK(test::fragment(cut, i) == test::fragment(full, source));
            CHECK(cut.messages()[i].tokens == entries[source].tokens);
        }
        if (omitted == 0) {
            CHECK(cut.text().data() == full.text().data());
        }
    }

    const Message last_huge[] = {{Role::User, "a"}, {Role::Assistant, "b"}, Message::image("id", 9000)};
    const auto huge = renderer.render(normalizer.normalize(last_huge));
    const auto none = truncator.truncate(huge, {100});
    CHECK(none.status());
    CHECK(none.messages().empty());
    CHECK(none.omitted_exchanges() == 2);
    const auto latest = truncator.truncate(huge, {huge.messages().back().tokens});
    CHECK(latest.messages().size() == 1);
    CHECK(latest.text().data() == huge.text().data() + huge.messages().back().offset);
}
