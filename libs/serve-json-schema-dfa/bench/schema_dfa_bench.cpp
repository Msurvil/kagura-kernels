#include <serve_json/token_mask.hpp>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;
using serve_json::Dfa;
using serve_json::State;
using serve_json::TokenMaskEngine;

constexpr std::string_view tool = R"({
  "type":"object","required":["tool","arguments"],"additionalProperties":false,
  "properties":{
    "tool":{"type":"string","enum":["search","lookup","summarize"]},
    "arguments":{"type":"object","required":["query"],"additionalProperties":false,
      "properties":{
        "query":{"type":"string"},"limit":{"type":"integer"},
        "filters":{"type":"array","items":{"type":"string","enum":["news","books","video"]}},
        "recent":{"type":"boolean"}
      }
    }
  }
})";

constexpr std::string_view extraction = R"({
  "type":"object","required":["records"],"additionalProperties":false,
  "properties":{
    "records":{"type":"array","items":{
      "type":"object","required":["sku","price","currency"],"additionalProperties":false,
      "properties":{
        "sku":{"type":"string","pattern":"^[A-Z]{2}-[0-9]{4}$"},
        "price":{"type":"number"},
        "currency":{"type":"string","enum":["USD","EUR","CNY","JPY"]},
        "labels":{"type":"array","items":{"type":"string"}},
        "discontinued":{"type":"boolean"},"note":{"type":"null"}
      }
    }}
  }
})";

std::vector<std::string> vocabulary() {
    std::vector<std::string> words;
    words.reserve(32768);
    for (unsigned i = 0; i < 256; ++i) words.emplace_back(1, static_cast<char>(i));
    for (auto word : {"{\"","\":","\":\"","\",\"","\":{","\":[" ,"\":[{\"","\"}","\"},","}]}",",\"",
                      "tool","arguments","query","search","limit","filters","recent","books","news",
                      "records","sku","price","currency","labels","note","discontinued","true",
                      "false","null","USD","EUR","12","99","00","AB","XY","science","history"})
        words.emplace_back(word);

    std::mt19937 random(0x5eed);
    constexpr std::string_view alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- .";
    while (words.size() < 32768) {
        std::string token;
        switch (random() % 8) {
        case 0: token = "\""; break;
        case 1: token = " "; break;
        case 2: token = ",\""; break;
        default: break;
        }
        unsigned length = 3 + random() % 9;
        for (unsigned i = 0; i < length; ++i) token += alphabet[random() % alphabet.size()];
        words.push_back(std::move(token));
    }
    return words;
}

struct Step {
    State before;
    std::size_t token;
};

std::vector<Step> trace(const Dfa& dfa, const std::vector<std::string>& words, std::string_view doc) {
    std::vector<Step> steps;
    auto state = dfa.start();
    while (!doc.empty()) {
        std::size_t id = static_cast<unsigned char>(doc.front());
        for (std::size_t i = 256; i < words.size(); ++i)
            if (words[i].size() > words[id].size() && doc.starts_with(words[i])) id = i;
        steps.push_back({state, id});
        if (!dfa.advance(state, words[id])) throw std::runtime_error("invalid benchmark trace");
        doc.remove_prefix(words[id].size());
    }
    if (!dfa.accepting(state)) throw std::runtime_error("incomplete benchmark trace");
    return steps;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Median of seven batches. Snapshot creation, tokenization and setup are
// outside the timed section. Observe the bit for the actual next token.
double latency(TokenMaskEngine& engine, const std::vector<Step>& steps, int repeats) {
    std::vector<std::uint64_t> mask(engine.mask_words());
    std::array<double,7> samples{};
    auto batch = [&] {
        for (const auto& step : steps) {
            engine.compute_mask(step.before, mask);
            std::size_t id = step.token;
            if (!(mask[id / 64] & (std::uint64_t{1} << (id % 64))))
                throw std::runtime_error("correct token absent from mask");
        }
    };
    batch();
    for (double& sample : samples) {
        auto start = Clock::now();
        for (int r = 0; r < repeats; ++r) batch();
        sample = elapsed_ms(start) * 1000 / (repeats * steps.size());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void measure(std::string_view name, std::string_view schema, std::string_view document,
             const std::vector<std::string>& words) {
    auto dfa = Dfa::compile(schema);
    auto start = Clock::now();
    for (unsigned i = 0; i < 200; ++i) dfa = Dfa::compile(schema);
    double compile_ms = elapsed_ms(start) / 200;
    auto steps = trace(dfa, words, document);
    auto copy = words;
    start = Clock::now();
    TokenMaskEngine cached(dfa, std::move(copy));
    double setup_ms = elapsed_ms(start);
    TokenMaskEngine direct(dfa, words, 0);
    double uncached = latency(direct, steps, 2);
    double warm = latency(cached, steps, 4000);
    std::cout << name << " steps=" << steps.size() << " compile_ms=" << compile_ms
              << " engine_ms=" << setup_ms << " uncached_us=" << uncached
              << " warm_us=" << warm << " warm_masks_per_sec="
              << static_cast<std::uint64_t>(1e6 / warm) << '\n';
}

} // namespace

int main() {
    auto words = ::vocabulary();
    std::cout << std::fixed << std::setprecision(4) << "vocab=" << words.size()
              << " seed=0x5eed cache=256\n";
    ::measure("tool", tool,
        R"({"tool":"search","arguments":{"query":"science history","limit":12,"filters":["books","news"],"recent":true}})",
        words);
    ::measure("extraction", extraction,
        R"({"records":[{"sku":"AB-1200","price":12.99,"currency":"USD","labels":["new","sale"],"note":null},{"currency":"EUR","price":-4.2e-3,"sku":"XY-9900","discontinued":false}]})",
        words);
    return 0;
}
