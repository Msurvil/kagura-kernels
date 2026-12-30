#include "check.hpp"

#include <array>

int main() {
    cn::Normalizer normalizer;
    const auto empty = normalizer.normalize({});
    CHECK(empty.status());
    CHECK(empty.messages().empty());

    const Message raw[] = {
        {Role::User, "one"}, {Role::System, "A"}, {Role::User, "two"},
        {Role::User, "three"}, {Role::Assistant, "yes"}, {Role::System, "B"},
        {Role::Assistant, "more"}, {Role::System, "C"}, {Role::User, "last"}};
    const auto history = normalizer.normalize(raw);
    CHECK(history.status());
    const auto messages = history.messages();
    CHECK(messages.size() == 4);
    CHECK(test::same(messages[0], {Role::System, "A\n\nB\n\nC"}));
    CHECK(test::same(messages[1], {Role::User, "one\ntwo\nthree"}));
    CHECK(test::same(messages[2], {Role::Assistant, "yes\nmore"}));
    CHECK(messages[3].content.data() == raw[8].content.data());
    cn::Normalizer second;
    const auto canonical = second.normalize(messages);
    CHECK(canonical.status());
    CHECK(canonical.messages().size() == messages.size());
    for (std::size_t i = 0; i < messages.size(); ++i) {
        CHECK(test::same(messages[i], canonical.messages()[i]));
    }

    const auto strict = normalizer.normalize(raw, {cn::OrphanPolicy::Reject, cn::SameRolePolicy::Reject});
    CHECK(strict.status().error == cn::Error::RepeatedRole);
    CHECK(strict.status().index == 2);
    CHECK(strict.messages().empty());
    const Message leading[] = {{Role::System, "rules"}, {Role::Assistant, "no question"}};
    CHECK(normalizer.normalize(leading).status().error == cn::Error::ExpectedUser);

    const Message system[] = {{Role::System, "left "}, {Role::System, " right"}};
    CHECK(normalizer.normalize(system).messages()[0].content == "left \n\n right");
    const Message blank[] = {{Role::User, {}}, {Role::User, {}}, {Role::Assistant, ""}};
    CHECK(normalizer.normalize(blank).messages()[0].content == "\n");

    // Exercise growth of the merge pool with many short strings.
    std::array<Message, 800> repeated{};
    for (std::size_t i = 0; i < repeated.size(); ++i) {
        repeated[i] = {(i / 2) % 2 == 0 ? Role::User : Role::Assistant, i % 2 == 0 ? "a" : "b"};
    }
    const auto merged = normalizer.normalize(repeated);
    CHECK(merged.messages().size() == 400);
    for (const auto& message : merged.messages()) {
        CHECK(message.content == "a\nb");
    }
    CHECK(normalizer.normalize(raw).messages()[0].content == "A\n\nB\n\nC");
}
