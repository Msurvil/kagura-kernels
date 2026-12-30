#include "chat_norm/chat_norm.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {

using chat_norm::Message;
using chat_norm::Role;
using Clock = std::chrono::steady_clock;

class Workload {
public:
    std::uint64_t run(std::size_t index) {
        std::array<char, 24> key{};
        const auto end = std::to_chars(key.data(), key.data() + key.size(), index).ptr;
        const std::string_view frame(key.data(), static_cast<std::size_t>(end - key.data()));
        const Message conversation[] = {
            {Role::System, "Use the supplied observations."},
            {Role::User, "Look at this frame."}, {Role::User, "Identify both objects."},
            Message::image(frame, 512 + index % 256),
            {Role::Assistant, "Checking both regions."},
            Message::call("left", "{\"region\":0}"), Message::call("right", "{\"region\":1}"),
            Message::result("right", "blue box"), Message::result("left", "green box"),
            {Role::Assistant, "The boxes are green and blue."},
            {Role::System, "Keep answers short."},
            {Role::User, "Compare them with this reference."}, Message::image("reference", 256),
            Message::call("compare", "{\"mode\":\"color\"}"), Message::result("compare", "green < blue"),
            {Role::Assistant, "The blue box is brighter."},
            {Role::User, "Does this crop match?"}, Message::image("crop", 128 + index % 64)};
        const auto style = index % 2 == 0 ? chat_norm::Format::ChatML : chat_norm::Format::RoleTags;
        const auto strategy = index % 4 < 2 ? chat_norm::Strategy::KeepSystemAndRecent
                                            : chat_norm::Strategy::SlidingSummaryWindow;
        const chat_norm::Budget budget{650 + (index * 17) % 700, strategy};
        const auto history = normalizer_.normalize(conversation);
        const auto full = renderer_.render(history, {style});
        const auto cut = truncator_.truncate(full, budget);
        if (!cut.status() || cut.total_tokens() > budget.max_prompt_tokens ||
            cut.omitted_exchanges() == 0 || cut.messages().back().message.content != "crop") {
            std::abort();
        }
        return cut.total_tokens() + cut.text().size() + 31 * cut.messages().size() +
               static_cast<unsigned char>(cut.text()[cut.text().size() / 2]);
    }

private:
    chat_norm::Normalizer normalizer_;
    chat_norm::Renderer renderer_;
    chat_norm::BudgetTruncator truncator_;
};

} // namespace

int main() {
    constexpr std::size_t count = 100000;
    Workload workload;
    std::vector<double> latency(count);
    for (std::size_t i = 0; i < 2000; ++i) {
        workload.run(i);
    }
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        const auto begin = Clock::now();
        checksum += workload.run(i);
        latency[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    }
    const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::sort(latency.begin(), latency.end());
    std::printf("%zu conversations, %.0f conversations/sec, %.3f us mean, "
                "%.3f us p50, %.3f us p95, checksum %llu\n",
                count, count / seconds, seconds * 1e6 / count, latency[count / 2 - 1],
                latency[95 * count / 100 - 1], static_cast<unsigned long long>(checksum));
}
