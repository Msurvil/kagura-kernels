// SPDX-License-Identifier: MIT
#pragma once

#include "syntax.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace http_router {

struct Route {
    std::string_view method, pattern;
    std::uint32_t id;
};

struct Param {
    std::string_view name, value;
};

template<std::size_t MaxParams>
struct Match {
    int status = 404;
    std::uint32_t id = 0;
    std::array<Param, MaxParams> params{};
    std::size_t param_count = 0;

    [[nodiscard]] constexpr std::string_view param(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < param_count; ++i) {
            if (params[i].name == name) return params[i].value;
        }
        return {};
    }
};

// Pattern strings must outlive the router. No mutation is possible after construction.
template<std::size_t MaxNodes = 128, std::size_t MaxParams = 8>
class RadixRouter {
    static_assert(MaxNodes > 0 && MaxNodes <= 65536);
    using Index = std::uint16_t;
    using View = std::string_view;

    // Index zero is the root and is never the target of an edge.
    struct Node {
        View label;
        Index first = 0, sibling = 0, wildcard = 0;
        bool segment_end = false;
        std::uint16_t methods = 0;
        std::array<std::uint32_t, detail::methods.size()> ids{};
    };

public:
    constexpr explicit RadixRouter(std::span<const Route> routes) noexcept {
        for (const auto& route : routes) {
            if (!insert(route)) {
                valid_ = false;
                break;
            }
        }
    }

    [[nodiscard]] constexpr bool valid() const noexcept { return valid_; }
    [[nodiscard]] constexpr std::size_t node_count() const noexcept { return used_; }

    [[nodiscard]] constexpr Match<MaxParams> match(View method, View path) const noexcept {
        if (!valid_ || (!path.starts_with('/') && path != "*")) return {};
        Match<MaxParams> result;
        Index at = 0;
        while (!path.empty()) {
            const View part = segment(path);
            const auto literal = find_literal(at, part);
            if (literal) {
                at = literal;
            } else {
                at = nodes_[at].wildcard;
                if (!at || part.size() <= 1) return {};
                result.params[result.param_count++] = {nodes_[at].label, part.substr(1)};
            }
        }
        const auto& leaf = nodes_[at];
        if (!leaf.methods) return {};
        const auto m = detail::method_index(method);
        if (!(leaf.methods & (1u << m))) {
            result.status = 405;
            return result;
        }
        result.status = 200;
        result.id = leaf.ids[m];
        return result;
    }

private:
    std::array<Node, MaxNodes> nodes_{};
    std::size_t used_ = 1;
    bool valid_ = true;

    // Keep the slash so even empty and trailing segments occupy a nonempty edge.
    static constexpr View segment(View& path) noexcept {
        const auto part = path.substr(0, path.find('/', 1));
        path.remove_prefix(part.size());
        return part;
    }

    constexpr Index allocate(View label) noexcept {
        if (used_ == MaxNodes) return 0;
        const auto index = static_cast<Index>(used_++);
        nodes_[index].label = label;
        return index;
    }

    // Literal siblings always have distinct first bytes, bounding each search by
    // the byte alphabet. A partial prefix alone cannot eclipse a wildcard.
    constexpr Index find_literal(Index at, View part) const noexcept {
        while (!part.empty()) {
            at = nodes_[at].first;
            while (at && nodes_[at].label.front() != part.front()) at = nodes_[at].sibling;
            if (!at || !part.starts_with(nodes_[at].label)) return 0;
            part.remove_prefix(nodes_[at].label.size());
        }
        return nodes_[at].segment_end ? at : 0;
    }

    constexpr Index insert_literal(Index at, View part) noexcept {
        while (!part.empty()) {
            Index* link = &nodes_[at].first;
            while (*link && nodes_[*link].label.front() != part.front())
                link = &nodes_[*link].sibling;
            if (!*link) {
                *link = allocate(part);
                return *link;
            }

            at = *link;
            Node& old = nodes_[at];
            std::size_t common = 1;
            while (common < part.size() && common < old.label.size() &&
                   part[common] == old.label[common]) ++common;
            if (common < old.label.size()) {
                const auto prefix = allocate(part.substr(0, common));
                if (!prefix) return 0;
                nodes_[prefix].first = at;
                nodes_[prefix].sibling = old.sibling;
                old.sibling = 0;
                old.label.remove_prefix(common);
                *link = at = prefix;
            }
            part.remove_prefix(common);
        }
        return at;
    }

    constexpr bool insert(const Route& route) noexcept {
        auto path = route.pattern;
        const auto m = detail::method_index(route.method);
        if (m == detail::methods.size() || (!path.starts_with('/') && path != "*") ||
            (path == "*" && route.method != "OPTIONS") || !detail::uri_chars(path, "/:@"))
            return false;

        Index at = 0;
        std::array<View, MaxParams> names{};
        std::size_t count = 0;
        while (!path.empty()) {
            const View part = segment(path);
            if (part.starts_with("/:")) {
                const View name = part.substr(2);
                if (count == MaxParams || name.empty()) return false;
                for (char c : name) {
                    if (!detail::alpha(c) && !detail::digit(c) && c != '_') return false;
                }
                for (std::size_t i = 0; i < count; ++i) {
                    if (names[i] == name) return false;
                }
                names[count++] = name;
                auto& edge = nodes_[at].wildcard;
                if (!edge) edge = allocate(name);
                if (!edge || nodes_[edge].label != name) return false;
                at = edge;
            } else {
                at = insert_literal(at, part);
                if (!at) return false;
            }
            nodes_[at].segment_end = true;
        }
        Node& leaf = nodes_[at];
        if (leaf.methods & (1u << m)) return false;
        leaf.methods |= static_cast<std::uint16_t>(1u << m);
        leaf.ids[m] = route.id;
        return true;
    }
};

} // namespace http_router
