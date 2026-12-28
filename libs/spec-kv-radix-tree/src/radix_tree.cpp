#include "spec_kv/radix_tree.hpp"
#include "spec_kv/spec_session.hpp"

#include <algorithm>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace spec_kv {

PrefixRadixTree::PrefixRadixTree(PagePool& pool, std::size_t max_nodes)
    : pool_(pool), max_nodes_(max_nodes) {
    if (max_nodes == 0U || max_nodes > kInvalidNode || pool.eviction_callback_ != nullptr) {
        throw std::invalid_argument("Invalid node capacity or pool already in use");
    }
    nodes_ = std::make_unique<Node[]>(max_nodes);
    page_nodes_ = std::make_unique<std::uint32_t[]>(pool.page_count());
    audit_refs_ = std::make_unique<std::size_t[]>(pool.page_count());
    std::fill_n(page_nodes_.get(), pool.page_count(), kInvalidNode);
    nodes_[0].used = true;
    used_nodes_ = 1U;
    for (std::size_t i = max_nodes; i > 1U; --i) {
        nodes_[i - 1U].next_sibling = free_node_;
        free_node_ = static_cast<std::uint32_t>(i - 1U);
    }
    pool_.set_eviction_callback(&PrefixRadixTree::eviction_thunk, this);
}

PrefixRadixTree::~PrefixRadixTree() {
    pool_.set_eviction_callback(nullptr, nullptr);
    for (std::size_t i = 0U; i < pool_.page_count(); ++i) {
        if (page_nodes_[i] != kInvalidNode) {
            pool_.release_tree(static_cast<PageId>(i));
        }
    }
}

std::uint32_t PrefixRadixTree::find_child(std::uint32_t parent, std::uint32_t token) const noexcept {
    auto child = nodes_[parent].first_child;
    while (child != kInvalidNode && nodes_[child].token < token) {
        child = nodes_[child].next_sibling;
    }
    return child != kInvalidNode && nodes_[child].token == token ? child : kInvalidNode;
}

// Called only for a missing edge, after capacity checks for the entire suffix.
std::uint32_t PrefixRadixTree::add_child(std::uint32_t parent, std::uint32_t token) noexcept {
    const auto id = free_node_;
    Node& node = nodes_[id];
    free_node_ = node.next_sibling;
    auto* link = &nodes_[parent].first_child;
    while (*link != kInvalidNode && nodes_[*link].token < token) {
        link = &nodes_[*link].next_sibling;
    }
    node.used = true;
    node.token = token;
    node.depth = nodes_[parent].depth + 1U;
    node.parent = parent;
    node.next_sibling = *link;
    *link = id;
    ++used_nodes_;
    return id;
}

std::uint32_t PrefixRadixTree::longest(std::span<const std::uint32_t> tokens) const noexcept {
    std::uint32_t node = 0U;
    for (const auto token : tokens) {
        const auto child = find_child(node, token);
        if (child == kInvalidNode) {
            break;
        }
        node = child;
    }
    return node;
}

// An incomplete chunk is a prefix of any descendant page in the same chunk.
// The next full boundary always owns a page, so this walks at most page_size - 1 edges.
PageId PrefixRadixTree::backing_page(std::uint32_t node) const noexcept {
    while (nodes_[node].page == kInvalidPage) {
        node = nodes_[node].first_child;
    }
    return nodes_[node].page;
}

MatchResult PrefixRadixTree::match_prefix(std::span<const std::uint32_t> tokens) const noexcept {
    return collect_match_pages(tokens, nullptr, nullptr, 0U);
}

MatchResult PrefixRadixTree::collect_match_pages(std::span<const std::uint32_t> tokens,
                                                 PageId* page_ids, std::size_t* page_lengths,
                                                 std::size_t capacity) const noexcept {
    MatchResult result{};
    const auto record = [&](PageId page, std::size_t length) {
        if (result.page_count < capacity && page_ids != nullptr && page_lengths != nullptr) {
            page_ids[result.page_count] = page;
            page_lengths[result.page_count] = length;
        }
        pool_.touch(page);
        ++result.page_count;
    };
    std::uint32_t node = 0U;
    std::size_t length = 0U;
    for (const auto token : tokens) {
        const auto child = find_child(node, token);
        if (child == kInvalidNode) {
            break;
        }
        node = child;
        ++result.matched_tokens;
        if (++length == pool_.page_size()) {
            record(nodes_[node].page, length);
            length = 0U;
        }
    }
    if (length != 0U) {
        record(backing_page(node), length);
    }
    prefix_hit_tokens_ += result.matched_tokens;
    result.complete = result.matched_tokens == tokens.size();
    return result;
}

PageId PrefixRadixTree::page_for_prefix(std::span<const std::uint32_t> prefix,
                                        std::size_t page_index) const noexcept {
    if (prefix.empty() || page_index > (prefix.size() - 1U) / pool_.page_size()) {
        return kInvalidPage;
    }
    auto node = longest(prefix);
    if (nodes_[node].depth != prefix.size()) {
        return kInvalidPage;
    }
    const auto start = page_index * pool_.page_size();
    const auto end = start + std::min(pool_.page_size(), prefix.size() - start);
    while (nodes_[node].depth > end) {
        node = nodes_[node].parent;
    }
    return backing_page(node);
}

bool PrefixRadixTree::insert(std::span<const std::uint32_t> tokens) noexcept {
    return insert_path(tokens, {});
}

bool PrefixRadixTree::insert_from_pages(std::span<const std::uint32_t> tokens,
                                        std::span<const PageId> sources,
                                        std::span<const std::size_t> lengths) noexcept {
    const auto size = pool_.page_size();
    const auto count = tokens.empty() ? 0U : 1U + (tokens.size() - 1U) / size;
    if (sources.size() != count || lengths.size() != count) {
        return false;
    }
    for (const auto id : sources) {
        if (!pool_.is_allocated(id) || pool_.ref_count(id) == 0U ||
            pool_.ref_count(id) == std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
        audit_refs_[id] = 0U;
    }
    for (std::size_t i = 0U; i < count; ++i) {
        const auto id = sources[i];
        const auto length = std::min(size, tokens.size() - i * size);
        if (++audit_refs_[id] != 1U || lengths[i] != length) {
            return false;
        }
        for (std::size_t offset = 0U; offset < length; ++offset) {
            if (pool_.read_token(id, offset) != tokens[i * size + offset]) {
                return false;
            }
        }
    }
    return insert_path(tokens, sources);
}

bool PrefixRadixTree::insert_path(std::span<const std::uint32_t> tokens,
                                  std::span<const PageId> sources) noexcept {
    auto node = longest(tokens);
    const std::size_t matched = nodes_[node].depth;
    if (matched == tokens.size()) {
        if (matched != 0U) {
            pool_.touch(backing_page(node));
        }
        return true;
    }
    if (tokens.size() - matched > max_nodes_ - used_nodes_) {
        return false;
    }

    // Preflight all pages before linking anything. A partial leaf can move to
    // the new endpoint if exclusive, or if the supplied page already holds the suffix.
    const auto size = pool_.page_size();
    const auto first = matched / size;
    const auto last = (tokens.size() - 1U) / size;
    const auto old = nodes_[node].page;
    const bool move_tail = matched % size != 0U && old != kInvalidPage &&
        (PagePool::eligible(pool_.frames_[old]) || (!sources.empty() && sources[first] == old));
    const auto source_for = [&](std::size_t i) {
        return !sources.empty() && pool_.tree_ref_count(sources[i]) == 0U
            ? sources[i] : kInvalidPage;
    };
    std::size_t required = 0U;
    for (auto i = first; i <= last; ++i) {
        if (!(i == first && move_tail) && source_for(i) == kInvalidPage) {
            ++required;
        }
    }
    if (required > pool_.free_pages()) {
        return false;
    }

    if (move_tail) {
        nodes_[node].page = kInvalidPage;
    } else if (old != kInvalidPage) {
        pool_.mark_cached(old, true);
    }
    std::size_t depth = matched;
    for (auto i = first; i <= last; ++i) {
        const auto start = i * size;
        const auto length = std::min(size, tokens.size() - start);
        while (depth < start + length) {
            node = add_child(node, tokens[depth++]);
        }
        const bool moving = i == first && move_tail;
        PageId page = moving ? old : source_for(i);
        if (page == kInvalidPage) {
            page = pool_.allocate_tree();
        } else if (!moving) {
            pool_.retain_tree(page);
        }
        if (sources.empty() || sources[i] != page) {
            std::copy_n(tokens.data() + start, length, pool_.frames_[page].tokens.begin());
        }
        nodes_[node].page = page;
        page_nodes_[page] = node;
        pool_.mark_cached(page, i != last);
        pool_.touch(page);
        if (!moving) {
            ++used_pages_;
        }
    }
    return true;
}

bool PrefixRadixTree::eviction_thunk(PageId page, void* context) noexcept {
    return static_cast<PrefixRadixTree*>(context)->evict_page(page);
}

void PrefixRadixTree::prune(std::uint32_t node) noexcept {
    while (node != 0U && nodes_[node].first_child == kInvalidNode) {
        if (nodes_[node].page != kInvalidPage) {
            pool_.mark_cached(nodes_[node].page, false);
            break;
        }
        const auto parent = nodes_[node].parent;
        auto* link = &nodes_[parent].first_child;
        while (*link != node) {
            link = &nodes_[*link].next_sibling;
        }
        *link = nodes_[node].next_sibling;
        nodes_[node] = Node{};
        nodes_[node].next_sibling = free_node_;
        free_node_ = node;
        --used_nodes_;
        node = parent;
    }
}

bool PrefixRadixTree::evict_page(PageId page) noexcept {
    const auto node = page_nodes_[page];
    if (node == kInvalidNode || nodes_[node].first_child != kInvalidNode ||
        !PagePool::eligible(pool_.frames_[page])) {
        return false;
    }
    nodes_[node].page = kInvalidPage;
    page_nodes_[page] = kInvalidNode;
    --used_pages_;
    pool_.release_tree(page);
    prune(node);
    return true;
}

std::size_t PrefixRadixTree::evict_cold(std::size_t limit) noexcept {
    return pool_.evict_cold(limit);
}

bool PrefixRadixTree::reset() noexcept {
    if (pool_.pinned_pages() != 0U) {
        return false;
    }
    evict_cold(used_pages_);
    prefix_hit_tokens_ = 0U;
    return used_pages_ == 0U;
}

TreeStats PrefixRadixTree::stats() const noexcept {
    TreeStats result{};
    result.total_pages = pool_.page_count();
    result.free_pages = pool_.free_pages();
    result.prefix_hit_tokens = prefix_hit_tokens_;
    for (std::size_t i = 0U; i < result.total_pages; ++i) {
        const auto& frame = pool_.frames_[i];
        if (frame.pins != 0U || frame.active_refs != 0U) {
            ++result.pinned_pages;
        }
        const auto id = page_nodes_[i];
        if (id != kInvalidNode && nodes_[id].first_child == kInvalidNode) {
            ++result.branch_count;
            result.max_depth = std::max<std::size_t>(result.max_depth, nodes_[id].depth);
            if (PagePool::eligible(frame)) {
                ++result.evictable_pages;
            }
        }
    }
    for (auto* session = sessions_; session != nullptr; session = session->next_) {
        if (session->active()) {
            ++result.active_branches;
        }
    }
    return result;
}

std::string PrefixRadixTree::export_dot() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "digraph radix {\n  n0 [label=\"root\"];\n";
    for (std::size_t i = 1U; i < max_nodes_; ++i) {
        const Node& node = nodes_[i];
        if (node.used) {
            out << "  n" << i << " [label=\"" << node.token;
            if (node.page != kInvalidPage) {
                out << " p" << node.page;
            }
            out << "\"];\n  n" << node.parent << " -> n" << i << ";\n";
        }
    }
    out << "}\n";
    return out.str();
}

TreeAudit PrefixRadixTree::audit_invariants() const noexcept {
    TreeAudit audit{};
    if (!pool_.verify_invariants() || pool_.eviction_callback_ != &eviction_thunk ||
        pool_.eviction_context_ != this || !nodes_[0].used || nodes_[0].depth != 0U ||
        nodes_[0].parent != kInvalidNode || nodes_[0].page != kInvalidPage ||
        nodes_[0].next_sibling != kInvalidNode) {
        return audit;
    }
    std::size_t free_count = 0U;
    for (auto id = free_node_; id != kInvalidNode; id = nodes_[id].next_sibling) {
        if (id >= max_nodes_ || nodes_[id].used || ++free_count >= max_nodes_) {
            return audit;
        }
    }

    // Strict sibling order and a single parent prohibit duplicate incoming
    // edges. Increasing depth prohibits cycles. N-1 edges then prove reachability.
    std::size_t edges = 0U;
    for (std::size_t i = 0U; i < max_nodes_; ++i) {
        const auto& node = nodes_[i];
        if (!node.used) {
            continue;
        }
        ++audit.nodes;
        if (i != 0U && (node.depth == 0U || node.depth >= max_nodes_)) {
            return audit;
        }
        auto previous = kInvalidNode;
        for (auto id = node.first_child; id != kInvalidNode; id = nodes_[id].next_sibling) {
            if (id >= max_nodes_ || !nodes_[id].used || nodes_[id].parent != i ||
                nodes_[id].depth != node.depth + 1U ||
                (previous != kInvalidNode && nodes_[previous].token >= nodes_[id].token)) {
                return audit;
            }
            previous = id;
            ++edges;
        }
        const bool leaf = node.first_child == kInvalidNode;
        if (i != 0U && leaf) {
            ++audit.leaves;
        }
        if (node.page == kInvalidPage) {
            if (i != 0U && (leaf || node.depth % pool_.page_size() == 0U)) {
                return audit;
            }
            continue;
        }
        ++audit.pages;
        if (!pool_.is_allocated(node.page) || page_nodes_[node.page] != i ||
            pool_.frames_[node.page].role != (leaf ? PagePool::Role::leaf : PagePool::Role::internal)) {
            return audit;
        }
        auto cursor = static_cast<std::uint32_t>(i);
        const auto length = 1U + (node.depth - 1U) % pool_.page_size();
        for (auto n = length; n != 0U; --n) {
            if (cursor >= max_nodes_ || !nodes_[cursor].used ||
                pool_.read_token(node.page, n - 1U) != nodes_[cursor].token) {
                return audit;
            }
            cursor = nodes_[cursor].parent;
        }
    }
    if (audit.nodes != used_nodes_ || audit.pages != used_pages_ || edges != audit.nodes - 1U ||
        free_count != max_nodes_ - audit.nodes) {
        return audit;
    }

    std::fill_n(audit_refs_.get(), pool_.page_count(), 0U);
    for (auto* session = sessions_; session != nullptr; session = session->next_) {
        if (!session->audit_invariants().ok) {
            return audit;
        }
        for (std::size_t i = 0U; i < session->page_count_; ++i) {
            ++audit_refs_[session->pages_[i]];
        }
        if (session->saved_tail_ != kInvalidPage) {
            ++audit_refs_[session->saved_tail_];
        }
    }
    for (std::size_t i = 0U; i < pool_.page_count(); ++i) {
        const auto id = page_nodes_[i];
        const auto page = static_cast<PageId>(i);
        if (id != kInvalidNode && (id >= max_nodes_ || !nodes_[id].used || nodes_[id].page != page)) {
            return audit;
        }
        if (pool_.tree_ref_count(page) != (id == kInvalidNode ? 0U : 1U) ||
            pool_.active_ref_count(page) != audit_refs_[i]) {
            return audit;
        }
    }
    audit.ok = true;
    return audit;
}

bool PrefixRadixTree::verify_invariants() const noexcept {
    return audit_invariants().ok;
}

}  // namespace spec_kv
