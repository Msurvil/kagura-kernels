#include "support.hpp"

int main() {
    const ge::GraphView graph{"quote \" and \t", test::nodes, test::edges};
    for (auto format : test::formats) {
        const std::string reference = test::render(graph, format);
        const auto probe = ge::serialize(graph, format, {});
        test::require(probe.error == ge::Error::insufficient_space && probe.bytes == reference.size());

        for (std::size_t capacity = 0; capacity <= reference.size() + 1; ++capacity) {
            std::string storage(capacity + 2, '#');
            auto buffer = std::span<char>(storage).subspan(1, capacity);
            const auto result = ge::serialize(graph, format, buffer);
            const bool fits = capacity >= reference.size();
            test::require(result.error == (fits ? ge::Error::none : ge::Error::insufficient_space));
            test::require(result.bytes == reference.size());
            const auto prefix = std::string_view(reference).substr(0, capacity);
            test::require(std::string_view(storage).substr(1, prefix.size()) == prefix);
            test::require(storage.front() == '#' && storage.back() == '#');
            if (capacity > reference.size()) test::require(buffer.back() == '#');
        }
    }
    return 0;
}
