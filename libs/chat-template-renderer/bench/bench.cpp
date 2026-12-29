// SPDX-License-Identifier: MIT
#include <chat_template/renderer.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using namespace chat_template;
using Array = Value::Array;
using Object = Value::Object;

constexpr std::string_view source =
    "{% if tools %}<tools>{{ tools|tojson }}</tools>\n{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{{ message.content|trim }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

Context conversation(int turns) {
    const Object schema{{"type", "object"}, {"required", Array{"city"}},
                        {"properties", Object{{"city", Object{{"type", "string"}}}}}};
    Array tools;
    for (const auto* name : {"weather", "local_time"}) {
        tools.emplace_back(Object{{"type", "function"},
            {"function", Object{{"name", name}, {"parameters", schema}}}});
    }
    Array messages{Object{{"role", "system"}, {"content", "Give concise travel advice."}}};
    for (int i = 0; i < turns; ++i) {
        messages.emplace_back(Object{{"role", "user"}, {"content", "What should I pack for Oslo?"}});
        messages.emplace_back(Object{{"role", "assistant"}, {"content", "Bring a rain jacket and warm layers."}});
    }
    return {{"messages", std::move(messages)}, {"tools", std::move(tools)},
            {"add_generation_prompt", true}};
}

template<class Operation>
double measure(int iterations, Operation op) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 7> samples{};
    for (int i = 0; i < 20; ++i) op();
    for (double& sample : samples) {
        const auto start = Clock::now();
        for (int i = 0; i < iterations; ++i) op();
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        sample = elapsed.count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(3);
    const auto compile_us = measure(2000, [] { (void)Template::compile(source); });
    std::cout << "compile (" << source.size() << " bytes) " << compile_us << " us\n";
    const auto compiled = Template::compile(source);
    for (int turns : {2, 10, 50}) {
        const auto ctx = conversation(turns);
        std::size_t bytes = 0;
        auto render_us = measure(10000 / turns, [&] { bytes = compiled.render(ctx).size(); });
        std::cout << turns << " turns (" << bytes << " bytes) " << render_us << " us/render\n";
    }
}
