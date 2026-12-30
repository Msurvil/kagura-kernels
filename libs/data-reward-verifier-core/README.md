# data-reward-verifier-core

A standalone MIT C++20 library for checking math answers and scoring test reports. The public functions take string views, use bounded stack storage, and keep no global state. There are no runtime dependencies beyond the standard library.

## Use

Link `reward_core::reward_core` after `add_subdirectory` or `find_package(reward_core CONFIG REQUIRED)` for an installed build.

```cpp
#include <reward_core/reward_core.hpp>
#include <cmath>

int main() {
    const auto value = reward_core::evaluate("\\boxed{\\frac{6}{9}}");
    const auto match = reward_core::compare("2*(x+1)", "2x+2");
    const auto grade = reward_core::grade_code(
        "1..4\nok 1\nok 2\nnot ok 3\nok 4",
        {.runtime_ms = 150, .warnings = 1, .formatting_violations = 1},
        {.runtime_budget_ms = 100});

    return value && value.exact && value.fraction == reward_core::Rational{2, 3}
        && match.reward() == 1.0 && grade && std::abs(grade.reward - 0.63) < 1e-12
        ? 0 : 1;
}
```

## Math

- `evaluate(text)` evaluates constants. `evaluate(text, 3)` binds the single ASCII letter in an expression to 3. Both sides of a comparison must use the same variable if present.
- The grammar includes decimal and scientific literals, grouping with parentheses or braces, unary signs, `+ - * / ^`, and implicit products such as `2x` and `x(x+1)`. Powers associate to the right and bind more tightly than a leading sign. Products and divisions associate to the left.
- Supported commands include `\frac{a}{b}`, `\dfrac`, `\tfrac`, `\sqrt{x}`, `\boxed{...}`, `\pi`, `\left( ... \right)`, `\cdot`, `\times` and `\div`. Plain `sqrt(x)` and `pi` also work.
- Exact literals and each reduced rational result must fit a signed 64-bit numerator and positive signed 64-bit denominator. Overflow is an error. Integer powers and perfect square roots preserve exactness. Exact comparisons use reduced terms, so `1/3` differs from `0.333333333333333333`.
- Pi, irrational roots and general fractional powers use finite doubles. If either result is approximate, comparison allows an absolute difference of `1e-14 + 1e-12 * max(|a|, |b|)`. Zero to the zeroth power and negative bases with nonintegral exponents are outside the supported domain.
- `compare(left, right, seed)` compiles each side once. Constants are compared directly. Variable expressions must agree at 12 distinct points drawn from signed integer and rational probes, including a check at zero. The default seed is reproducible. Up to 240 probes are tried, skipping undefined points such as poles. Overflow stops evaluation. Sampling checks agreement on the common domain and can miss differences elsewhere. It provides no proof of identity or domain equality.
- Each input is limited to 4,096 bytes, 48 levels of recursion and 256 instructions. An invalid comparison scores zero. Inspect `Comparison::error` to distinguish errors from a valid mismatch.

## Code rewards

Pass a trusted runner's output to `parse_report` for counts or `grade_code` for a reward. The library reads summaries and never runs submitted code. The default format is detected automatically. An explicit `Format` selects a parser.

| Format | Accepted input |
| --- | --- |
| TAP | Flat `ok` and `not ok` lines, optional plan, sequential explicit indices, comments and indented diagnostics. SKIP and TODO count as skipped. |
| CTest | A single `75% tests passed, 1 tests failed out of 4` summary. Entries marked `(Skipped)` in the tests-did-not-run listing receive no credit. |
| JUnit | XML `testsuite` or `testsuites` summaries with quoted counts, or `Tests run: 4, Failures: 1, Errors: 0, Skipped: 0`. Errors count as failures. Nested suites are summed once and checked against declared aggregates. |

The XML reader uses suite counts, ignores individual case bodies, and rejects document types. Reports are limited to 1 MiB, 32 XML levels and 32-bit unsigned counts. Empty, malformed or inconsistent reports and invalid constraints yield an error and zero reward.

Supply runtime in milliseconds and warning and formatting counts separately. With the default penalty weights the calculation is

```text
passed   = total - failed - skipped
overtime = clamp((runtime_ms - budget_ms) / budget_ms, 0, 1)
reward   = clamp(passed / total - 0.10 * overtime
                 - 0.02 * warnings - 0.05 * formatting_violations, 0, 1)
```

A zero budget disables overtime. Times must be finite and nonnegative. Each weight in `Policy` must be in [0, 1]. `better(a, b)` prefers a valid grade, a higher reward, a higher pass fraction, more passes, fewer failures, fewer skips, fewer formatting violations, fewer warnings, then a shorter runtime. Keep the first entry on an exact tie.

## Build and verify

Use CMake 3.21 or newer. The commands use the workspace's `oss-build-slot` scheduler. On a standalone machine the scheduler prefix can be omitted.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DREWARD_CORE_SANITIZERS=ON -DREWARD_CORE_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/reward_core_bench
```

The nine suites cover exact arithmetic, syntax, identities and counterexamples, invalid inputs, summaries, grading, numerical parity, deterministic replay and zero C++ heap allocations in the verification paths. Tests and benchmarks default to off when used as a subdirectory.

## Benchmark

The single-threaded benchmark checks every result in five rounds of 120,000 items per category. The math workload mixes four variable comparisons and four constants. The code workload cycles through two examples of each report format with penalties enabled. Latency is elapsed time per item in the median round.

Measured on Linux x86-64 with GCC 13.3.0 in Release mode. All 1,200,000 checks matched their expected outcomes.

| Workload | Correct per round | Verifications/sec | ns/item |
| --- | ---: | ---: | ---: |
| Math | 120,000 / 120,000 | 601,941 | 1,661.3 |
| Code | 120,000 / 120,000 | 10,232,741 | 97.7 |
