#include "check.hpp"

int main() {
    constexpr auto sliding = cn::Strategy::SlidingSummaryWindow;
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    const Message input[] = {{Role::System, "guide"},
        {Role::User, "  map <1>\nprivate"}, Message::image("secret", 2048),
        Message::call("lookup", "private"), Message::result("lookup", "private"),
        {Role::User, "two"}, {Role::Assistant, "second"},
        {Role::User, "three"}, {Role::Assistant, "third"},
        {Role::User, "latest"}};
    const auto full = renderer.render(normalizer.normalize(input), {cn::Format::RoleTags});
    CHECK(full.status());
    const auto entries = full.messages();
    const auto min_window = entries.front().tokens + entries.back().tokens;
    const auto greedy_cost = min_window + entries[5].tokens + entries[6].tokens +
                             entries[7].tokens + entries[8].tokens;
    const auto exact = truncator.truncate(full, {greedy_cost, sliding});
    CHECK(exact.status());
    CHECK(exact.summarized());
    CHECK(exact.omitted_exchanges() == 3);
    CHECK(exact.messages().size() == 4);
    CHECK(exact.text() == "<system>guide</system>\n"
                          "<user>[Earlier requests]\n- two\n- three</user>\n"
                          "<assistant>[Replies omitted]</assistant>\n<user>latest</user>\n");
    CHECK(exact.total_tokens() <= greedy_cost);
    test::verify_offsets(exact);

    const auto roomy = truncator.truncate(full, {greedy_cost + 160, sliding});
    CHECK(roomy.summarized());
    CHECK(roomy.omitted_exchanges() == 1);
    CHECK(roomy.text().find("private") == std::string_view::npos);
    CHECK(roomy.text().find("secret") == std::string_view::npos);
    CHECK(test::fragment(roomy, 1) == "<user>[Earlier requests]\n- map &lt;1&gt;</user>\n");
    CHECK(test::fragment(roomy, 0) == test::fragment(full, 0));
    CHECK(roomy.total_tokens() == roomy.text().size());
    const auto cost = roomy.total_tokens() - greedy_cost;
    cn::BudgetTruncator second;
    const auto again = second.truncate(roomy, {greedy_cost});
    CHECK(!again.summarized());
    CHECK(again.omitted_exchanges() == 1);

    CHECK(truncator.truncate(full, {greedy_cost + cost, sliding, cost}).summarized());
    const auto capped = truncator.truncate(full, {greedy_cost + cost, sliding, cost - 1});
    CHECK(!capped.summarized());
    CHECK(capped.total_tokens() == greedy_cost);
    CHECK(capped.omitted_exchanges() == 1);
    CHECK(!truncator.truncate(full, {greedy_cost + cost, sliding, 0}).summarized());
    const auto protect = truncator.truncate(full, {min_window, sliding});
    CHECK(protect.messages().size() == 2);
    CHECK(protect.messages().back().message.content == "latest");
    CHECK(!protect.summarized());
    CHECK(!truncator.truncate(full, {full.total_tokens(), sliding}).summarized());

    const auto long_line = std::string(60, 'a') + "\xe2\x82\xac" + "more";
    const Message utf[] = {{Role::User, long_line}, Message::image("asset", 2048),
                           {Role::Assistant, "ok"}, {Role::User, "last"}};
    const auto shortened = truncator.truncate(renderer.render(normalizer.normalize(utf)), {320, sliding});
    CHECK(shortened.summarized());
    CHECK(shortened.messages()[0].message.content == "[Earlier requests]\n- " + std::string(60, 'a') + "...");
    CHECK(shortened.total_tokens() == shortened.text().size());
    test::verify_offsets(shortened);
    const Message images[] = {Message::image("big", 500), {Role::Assistant, "done"}, {Role::User, "last"}};
    const auto image_only = truncator.truncate(renderer.render(normalizer.normalize(images)), {300, sliding});
    CHECK(!image_only.summarized());
    CHECK(image_only.messages().size() == 1);
}
