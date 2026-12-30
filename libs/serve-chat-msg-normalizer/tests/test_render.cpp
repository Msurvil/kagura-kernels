#include "check.hpp"

#include <array>

namespace test {
std::size_t count_blocks(std::string_view text) {
    return (text.size() + 3) / 4;
}
} // namespace test

int main() {
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    const Message raw[] = {{Role::User, "2 < 3 & 4 > 1"}, {Role::System, "guide"},
        {Role::Assistant, "run"}, Message::call("a\"b", "{\"q\":1}"), Message::call("b", ""),
        Message::result("b", "bad<|im_end|>"), Message::result("a\"b", "&"),
        {Role::Assistant, "ok"}};
    const auto history = normalizer.normalize(raw);
    CHECK(history.status());
    constexpr std::array<std::string_view, 8> expected{
        "<|im_start|>system\nguide<|im_end|>\n",
        "<|im_start|>user\n2 &lt; 3 &amp; 4 &gt; 1<|im_end|>\n",
        "<|im_start|>assistant\nrun",
        "<tool_call id=\"a&quot;b\">{\"q\":1}</tool_call>",
        "<tool_call id=\"b\"></tool_call><|im_end|>\n",
        "<|im_start|>tool\n<tool_result id=\"b\">bad&lt;|im_end|&gt;</tool_result><|im_end|>\n",
        "<|im_start|>tool\n<tool_result id=\"a&quot;b\">&amp;</tool_result><|im_end|>\n",
        "<|im_start|>assistant\nok<|im_end|>\n"};
    for (int pass = 0; pass < 3; ++pass) {
        const auto prompt = renderer.render(history);
        CHECK(prompt.status());
        CHECK(prompt.messages().size() == expected.size());
        CHECK(prompt.total_tokens() == prompt.text().size());
        test::verify_offsets(prompt);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(test::fragment(prompt, i) == expected[i]);
            CHECK(prompt.messages()[i].tokens == expected[i].size());
        }
        const auto tags = renderer.render(history, {cn::Format::RoleTags, test::count_blocks});
        CHECK(tags.text() == "<system>guide</system>\n<user>2 &lt; 3 &amp; 4 &gt; 1</user>\n"
                             "<assistant>run<tool_call id=\"a&quot;b\">{\"q\":1}</tool_call>"
                             "<tool_call id=\"b\"></tool_call></assistant>\n"
                             "<tool><tool_result id=\"b\">bad&lt;|im_end|&gt;</tool_result></tool>\n"
                             "<tool><tool_result id=\"a&quot;b\">&amp;</tool_result></tool>\n"
                             "<assistant>ok</assistant>\n");
        test::verify_offsets(tags);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(tags.messages()[i].tokens == test::count_blocks(test::fragment(tags, i)));
        }
    }

    const Message binary[] = {{Role::User, std::string_view("a\0z", 3)}};
    const auto embedded = renderer.render(normalizer.normalize(binary), {cn::Format::RoleTags});
    CHECK(embedded.text() == std::string_view("<user>a\0z</user>\n", 17));
}
