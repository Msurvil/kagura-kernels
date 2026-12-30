# serve-think-loop-guard

A standalone MIT C++20 library for streaming token generation. **Answer Reserve**
keeps room for a final answer. **Loop Guard** checks each new suffix for repeated
tokens and can also compare decoded sentences or lines. No external dependencies.

## Integration

Link the CMake target `think_loop`. Use one controller and guard per stream.
Replace the example closing IDs with the tokenizer's complete transition sequence.

```cpp
#include <array>
#include <think_loop/think_loop.hpp>

template<class Host>
think_loop::LoopReason generate(Host& host) {
    using namespace think_loop;
    constexpr std::array<TokenId, 2> close{90, 91};
    ThinkBudgetController budget(512, {.max_think_tokens = 320, .min_answer_reserve = 128}, close);
    LoopGuard guard;
    while (budget.remaining_tokens() != 0) {
        const auto phase = budget.phase();
        const auto id = *budget.next([&](Phase p) { return host.sample(p); });
        host.emit(id); // Feed every ID back to the decoder, including forced IDs.
        if (phase != Phase::Reasoning) {
            continue;
        }
        const auto event = guard.observe_token(id, host.piece(id));
        const auto stop = think_loop::apply_action(event, budget, [&](LoopEvent e) {
            host.penalize(e);
        });
        if (stop != LoopReason::None) {
            return stop;
        }
    }
    return LoopReason::None;
}
```

### Answer Reserve

`next` counts every emitted ID against the total and returns an empty optional at
exhaustion. When the think cap is reached or only the closing sequence plus the
reserve fits, the controller moves from `Reasoning` to `ClosingThink`. It emits
the copied closing IDs without sampling, then switches to `Answering`. A natural
end of reasoning can request the same transition with `finish_reasoning()`.

A zero reserve is raised to one. If the initial budget cannot fit closure and
reserve together, generation starts directly in answer mode. An empty closing
sequence switches phases immediately. The controller guarantees answer capacity
for a positive budget. The host controls early stops and answer content.

### Loop Guard

- `observe_token(id)` reports the shortest exact period up to `max_period`
  (1–256, default 256) after `repetitions` consecutive copies (default 2).
  A clean cycle of period *p* first qualifies at *R × p* tokens. Events repeat
  while the suffix qualifies. A period of zero denotes no token match.
- Supply a decoded piece for sentence matching. ASCII case is folded, and
  `. ! ?` or a line break ends a sentence. Call `finish_text()` to flush a
  trailing fragment. Runs of 5–64 word sentences may differ from the first
  by one word insertion, deletion or substitution. Word hashes are compared.
  `sentence_repetitions` defaults to 3, accepts 2 or more, and 0 disables it.
  Exact token matches take precedence on the same call.
- With text, `ContentKind::Auto` recognizes common structured line prefixes
  including pipes, braces, numbered markers and triple-backtick fences.
  Tokens touching those spans break both histories. Pass `ContentKind::Prose`
  to bypass this heuristic or `ContentKind::Structured` for known literal
  spans. IDs alone cannot distinguish intentional copies from degeneration.
- `apply_action` dispatches `LoopGuardConfig::action`. `ForceExitThinking`
  requests closure by default. `SoftPenalty` invokes the host's penalty
  callback. `StopWithReason` returns the reason for the host to stop.
  Call `guard.reset()` and `budget.reset(total)` before reusing a stream.

Construction allocates the closing sequence and a circular token history.
Observation, closure and reset allocate nothing in the library. A rolling
bigram index finds candidate periods, prefix hashes reject mismatches, and
token comparisons verify matches. Each period tracks its verified range so
overlapping suffixes reuse previous comparisons. For the fixed 256-period
bound this gives amortized O(1) work per ID and O(*R × max_period*) history.
Decoded pieces add work linear in their byte count.

## Build and verify

Use CMake 3.20 or newer. The commands below use this workspace's build wrapper.
Outside this workspace, omit `oss-build-slot` and select an available compiler.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DTHINK_LOOP_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/think_loop_bench
```

All eight CTests passed on Linux x86-64 in Release and with ASan + UBSan.
Coverage includes all 256 periods at 2, 3 and 7 copies, 440,000 comparisons
with a direct suffix scan, 6,400 budget combinations and zero observed C++
heap allocations after setup.

### Measured Release results

Linux x86-64, GCC 13.3, median of seven passes over 1,000,000 precomputed IDs
each. The timed loop calls `observe_token(id)` and sums the reported periods.

| Stream | ns/token | Million tokens/s |
| --- | ---: | ---: |
| Mixed context and loops | 13.21 | 75.67 |
| Sustained period 64 | 16.19 | 61.75 |

The mixed stream has 1,000 blocks of 1,000 tokens. Each group of four blocks
contains one control and three loops of periods 1, 5 and 64. Each loop ends
after two copies. A hit requires the correct period on the final token.
Recall and precision were both **100% (750/750)**. Separate tests using decoded
pieces and automatic structure recognition recorded **0 false triggers in 9**
code, table and list samples. These results describe the tested inputs and host.
