# serve-chat-msg-normalizer

A standalone C++20 library for normalizing chat history, rendering a prompt, and fitting it to a token budget. It uses only the standard library. Distributed under the [MIT license](LICENSE).

## Use

Add this directory with CMake's `add_subdirectory` and link `chat_norm::chat_norm`. Include `<chat_norm/chat_norm.hpp>`.

```cpp
#include <chat_norm/chat_norm.hpp>
#include <iostream>

int main() {
    using namespace chat_norm;
    const Message input[] = {
        {Role::System, "Answer briefly."},
        {Role::User, "What color is the car?"},
        Message::image("frame-1", 256),
        {Role::Assistant, "Checking."},
        Message::call("c1", "sample car"),
        Message::result("c1", "blue"),
        {Role::Assistant, "Blue."},
        {Role::User, "How certain are you?"}
    };
    Normalizer normalizer;
    Renderer renderer;
    BudgetTruncator truncator;
    const auto history = normalizer.normalize(input);
    const auto full = renderer.render(history, {Format::ChatML});
    const auto prompt = truncator.truncate(full, {512, Strategy::KeepSystemAndRecent});
    if (!prompt.status()) {
        return 1;
    }
    std::cout << prompt.text();
}
```

Errors propagate through all three stages. Check `status().error` and `status().index` for the failing input or canonical message, when available. Errors return empty views and zero tokens.

**Lifetimes.** Message strings, histories and prompts are borrowed views. Keep input bytes unchanged and each workspace alive and unmoved until done with its results. A new operation on a workspace invalidates its previous output and downstream views. Use separate workspaces to reprocess a result, or reuse the original rendered prompt for many budgets. Use one set per concurrent worker. Copy `prompt.text()` into a string for long-term storage.

## Conversation rules

- System messages move to the front in input order, joined by two newlines. Adjacent user or assistant texts join with one newline. Set `NormalizeOptions::same_role` to `SameRolePolicy::Reject` to reject adjacent text instead. Whitespace is preserved.
- An exchange begins with a user turn. Text and images in that turn share a frame in their original order. An image can stand alone. Empty and system-only histories are valid. A leading assistant response is an error.
- An assistant turn may include text and one or more calls. A call also works without preceding text. Each batch of calls must be followed by one result per ID in any order. Each result has its own tool frame. Another assistant turn can follow tool output. The history can end at a user turn, an assistant reply or a completed batch.
- Call IDs are nonempty and unique across the history. Results must match the immediately preceding batch after system hoisting. The default rejects orphans. `normalizer.normalize(input, {OrphanPolicy::Drop})` removes unmatched calls and results and reports `dropped_orphans()`. Duplicate calls, duplicate results in a batch and malformed fields remain errors.

## Rendering and accounting

`Format::ChatML` wraps turns in `<|im_start|>user\n…<|im_end|>\n` and `Format::RoleTags` uses `<user>…</user>\n`. The other frame names are `system`, `assistant` and `tool`. Calls and results carry their IDs in `<tool_call id="…">…</tool_call>` and `<tool_result id="…">…</tool_result>`. Content escapes `&`, `<` and `>`. Attribute values also escape double quotes. No generation prefix is appended.

Each `RenderedMessage` records the canonical message, byte offset, byte length, token count and whether it starts an exchange. The first part pays for the opening frame and the last part pays for the closing frame. An image's declared cost replaces the entire `<image id="…"/>` marker. Its key must be nonempty and its cost may be zero.

The default counter charges one token per text byte. To customize it, pass `{Format::RoleTags, my_counter}` with a deterministic `std::size_t my_counter(std::string_view)`. It receives each complete non-image fragment and any opening or closing frame on an image separately. Counts are exact for this additive contract. Tokenizers that merge across fragment boundaries can give different totals on the whole string. Checked addition reports `Error::TokenOverflow` on overflow.

## Budget behavior

Both strategies keep the system frame and a contiguous suffix of complete exchanges. Dropping an exchange removes its entire tool sequence, including assistant text, parallel calls, all results and follow-up batches. If the newest exchange cannot fit, only the system remains, or the prompt is empty. A system frame alone over budget produces `Error::SystemTooLarge`.

- `KeepSystemAndRecent` keeps the longest fitting suffix.
- `SlidingSummaryWindow` first tries to fit an extractive summary beside that suffix. It quotes the first nonblank user line from up to three recent omitted requests, clipping each to 64 bytes at a UTF-8 boundary. A labeled user turn and an assistant marker `[Replies omitted]` keep excerpts separate from system instructions. The combined cost is capped by `Budget::max_summary_tokens` (default 192). It tries fewer excerpts before shortening the suffix, protects the newest fitting exchange, and falls back to the longest suffix if no summary fits. Zero disables summaries.

`omitted_exchanges()` counts omitted originals. `summarized()` flags the synthetic exchange. The truncator returns the input view when it fits and can borrow a suffix directly when there is no prefix. Workspaces reuse buffer capacity. Unchanged message content stays borrowed.

## Build and verify

CMake 3.20 or later and a C++20 compiler are required. The commands below use this workspace's build scheduler. Omit the `oss-build-slot` prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DCHAT_NORM_BUILD_BENCHMARK=ON
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/chat_norm_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCHAT_NORM_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration builds, select Release with `--config Release` and pass `-C Release` to CTest. The sanitizer option targets GCC and Clang. Nine tests cover normalization, tool validation, vision costs, both templates, budget boundaries, summaries, overflow, zero allocations after warm-up and 60,000 budget checks on 3,000 seeded histories.

## Benchmark

`bench/chat_norm_bench.cpp` runs 2,000 warm-up iterations followed by 100,000 timed conversations on one thread. Each contains three exchanges with images, parallel calls, a follow-up lookup and a final question. Each iteration constructs the input, normalizes, renders and truncates it. The workload cycles through both templates and strategies with budgets from 650 through 1,349.

On Linux x86-64 with GCC 13.3 in Release, the median-throughput run of five measured **800,040 conversations/sec**. Mean latency was 1.250 µs, p50 was 1.230 µs and p95 was 1.430 µs. All five runs produced checksum `145121588`.
