#include "check.hpp"

int main() {
    cn::Normalizer normalizer;
    const cn::NormalizeOptions clean{cn::OrphanPolicy::Drop};
    const Message parallel[] = {
        {Role::User, "compare"}, {Role::Assistant, "checking"},
        Message::call("a", "first"), {Role::System, "rules"}, Message::call("b", "second"),
        Message::result("b", "2"), Message::result("a", "1"),
        Message::call("c", "combine"), Message::result("c", "3"), {Role::Assistant, "done"}};
    const auto valid = normalizer.normalize(parallel);
    CHECK(valid.status());
    CHECK(valid.dropped_orphans() == 0);
    CHECK(valid.messages().size() == 10);
    CHECK(valid.messages()[0].role == Role::System);
    CHECK(test::same(valid.messages()[5], parallel[5]));
    CHECK(test::same(valid.messages()[6], parallel[6]));

    const Message mixed[] = {
        Message::result("z", ""), {Role::User, "u"}, Message::call("x", "keep"),
        Message::call("y", "lost"), Message::result("w", "?"), Message::result("x", "kept"),
        {Role::Assistant, "a"}, Message::call("v", "lost"), {Role::Assistant, "b"}};
    const auto rejected = normalizer.normalize(mixed);
    CHECK(rejected.status().error == cn::Error::OrphanResult);
    CHECK(rejected.status().index == 0);
    CHECK(rejected.messages().empty());
    const auto dropped = normalizer.normalize(mixed, clean);
    CHECK(dropped.status());
    CHECK(dropped.dropped_orphans() == 4);
    CHECK(dropped.messages().size() == 4);
    CHECK(test::same(dropped.messages()[1], mixed[2]));
    CHECK(test::same(dropped.messages()[2], mixed[5]));
    CHECK(dropped.messages()[3].content == "a\nb");

    const Message crossed[] = {{Role::User, "u"}, Message::call("id", ""),
                               {Role::User, "next"}, Message::result("id", "")};
    CHECK(!normalizer.normalize(crossed).status());
    const auto repaired = normalizer.normalize(crossed, clean);
    CHECK(repaired.dropped_orphans() == 2);
    CHECK(repaired.messages().size() == 1);
    CHECK(repaired.messages()[0].content == "u\nnext");
    // A result cannot look ahead to a different batch, even if its ID exists.
    const Message future[] = {{Role::User, "u"}, Message::call("x", "one"),
        Message::result("y", "early"), Message::result("x", "ok"),
        Message::call("y", "two"), Message::result("y", "late")};
    CHECK(normalizer.normalize(future).status().error == cn::Error::OrphanResult);
    const auto ordered = normalizer.normalize(future, clean);
    CHECK(ordered.status() && ordered.dropped_orphans() == 1);
    CHECK(ordered.messages().size() == 5);
    CHECK(ordered.messages().back().content == "late");
    const Message dangling[] = {{Role::User, ""}, Message::call("id", "")};
    CHECK(normalizer.normalize(dangling).status().error == cn::Error::OrphanCall);
    const Message duplicates[] = {{Role::User, ""}, Message::call("id", ""),
                                  Message::result("id", ""), Message::call("id", "")};
    CHECK(normalizer.normalize(duplicates, clean).status().error == cn::Error::DuplicateCall);
    const Message double_result[] = {{Role::User, ""}, Message::call("id", ""),
                                     Message::result("id", ""), Message::result("id", "")};
    CHECK(normalizer.normalize(double_result, clean).status().error == cn::Error::DuplicateResult);
    const Message leading[] = {Message::call("id", ""), Message::result("id", "")};
    CHECK(normalizer.normalize(leading).status().error == cn::Error::ExpectedUser);
    const Message invalid_id[] = {Message::call("", "missing")};
    CHECK(normalizer.normalize(invalid_id, clean).status().error == cn::Error::InvalidMessage);
}
