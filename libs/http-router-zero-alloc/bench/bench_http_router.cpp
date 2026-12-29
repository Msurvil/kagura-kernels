// SPDX-License-Identifier: MIT
#include <http_router.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using namespace http_router;

constexpr Route routes[]{
    {"GET", "/health", 1}, {"GET", "/v1/models", 2}, {"POST", "/v1/chat/completions", 3},
    {"POST", "/v1/completions", 4}, {"GET", "/v1/files/:id", 5},
    {"DELETE", "/v1/files/:id", 6}, {"POST", "/v1/embeddings", 7}};
constexpr RadixRouter<> router{routes};
static_assert(router.valid());

std::string make_request() {
    const std::string body = R"({"model":"demo","messages":[{"role":"user","content":"Hello"}],"stream":true})";
    return "POST /v1/chat/completions HTTP/1.1\r\n"
           "Host: api.example.test\r\n"
           "Authorization: Bearer <API_TOKEN>\r\n"
           "Content-Type: application/json\r\n"
           "Accept: text/event-stream\r\n"
           "X-Request-Id: 00000000\r\n"
           "Connection: keep-alive\r\n"
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

} // namespace

int main() {
    auto input = make_request();
    const auto offset = input.find("00000000");
    HttpRequestParser<> parser;
    constexpr std::uint32_t iterations = 250000;
    std::array<double, 5> samples{};
    for (std::size_t batch = 0; batch <= samples.size(); ++batch) {
        std::uint64_t checksum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < iterations; ++i) {
            input[offset] = static_cast<char>('0' + i % 10);
            parser.reset();
            const auto result = parser.parse(input);
            const auto& r = parser.request();
            const auto match = router.match(r.method, r.path);
            if (result.state != ParseState::complete || match.status != 200) return 1;
            checksum += result.consumed + match.id;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (checksum != (input.size() + 3) * iterations) return 1;
        if (batch) samples[batch - 1] = std::chrono::duration<double, std::nano>(elapsed).count()
                                       / iterations;
    }
    std::sort(samples.begin(), samples.end());
    const double ns = samples[samples.size() / 2];
    std::printf("POST /v1/chat/completions (%zu bytes, median of %zu x %u)\n"
                "%.3f M reqs/s, %.1f ns/req\n",
                input.size(), samples.size(), iterations, 1000.0 / ns, ns);
}
