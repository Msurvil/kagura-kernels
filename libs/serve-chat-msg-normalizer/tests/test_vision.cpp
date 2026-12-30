#include "check.hpp"

namespace test {
std::size_t one_per_fragment(std::string_view text) {
    CHECK(text.find("<image") == std::string_view::npos);
    return 1;
}
} // namespace test

int main() {
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    const Message input[] = {
        Message::image("u&v", 127), {Role::User, "see"}, Message::image("b", 256),
        Message::image("c", 0), {Role::User, "what?"}, {Role::Assistant, "a"},
        Message::image("only", 499)};
    const auto history = normalizer.normalize(input);
    CHECK(history.status());
    CHECK(history.messages().size() == 7);

    constexpr cn::ChatTemplate style{cn::Format::RoleTags};
    const auto full = renderer.render(history, style);
    CHECK(full.status());
    CHECK(full.text() == "<user><image id=\"u&amp;v\"/>see<image id=\"b\"/><image id=\"c\"/>what?</user>\n"
                         "<assistant>a</assistant>\n<user><image id=\"only\"/></user>\n");
    test::verify_offsets(full);
    const auto entries = full.messages();
    CHECK(entries[0].tokens == 6 + 127);
    CHECK(entries[1].tokens == 3);
    CHECK(entries[2].tokens == 256);
    CHECK(entries[3].tokens == 0);
    CHECK(entries[4].tokens == 5 + 8);
    CHECK(entries[5].tokens == 25);
    CHECK(entries[6].tokens == 6 + 499 + 8);
    CHECK(full.total_tokens() == 943);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        CHECK(entries[i].starts_exchange == (i == 0 || i == 6));
    }
    CHECK(truncator.truncate(full, {512}).messages().empty());
    const auto only = truncator.truncate(full, {513});
    CHECK(only.messages().size() == 1);
    CHECK(test::same(only.messages()[0].message, input[6]));
    CHECK(only.text() == "<user><image id=\"only\"/></user>\n");
    CHECK(only.total_tokens() == 513);
    test::verify_offsets(only);

    const auto custom = renderer.render(history, {cn::Format::ChatML, test::one_per_fragment});
    CHECK(custom.total_tokens() == 127 + 256 + 499 + 6);
    CHECK(custom.messages()[0].tokens == 128);
    CHECK(custom.messages()[6].tokens == 501);

    const Message ends_in_image[] = {{Role::User, "look"}, Message::image("id", 65)};
    const auto ending = renderer.render(normalizer.normalize(ends_in_image), style);
    CHECK(ending.messages()[1].tokens == 65 + 8);
    CHECK(ending.total_tokens() == 83);
}
