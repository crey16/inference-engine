#include "constraint.h"

#include <algorithm>
#include <stdexcept>

namespace engine {

ChoiceConstraint::ChoiceConstraint(const std::vector<std::vector<int32_t>>& choices) {
    if (choices.empty()) throw std::runtime_error("choice list is empty");
    nodes_.emplace_back();  // root
    for (size_t c = 0; c < choices.size(); ++c) {
        if (choices[c].empty()) throw std::runtime_error("a choice is empty");
        size_t node = 0;
        for (int32_t id : choices[c]) {
            Node& n = nodes_[node];
            auto it = std::lower_bound(n.next_tokens.begin(), n.next_tokens.end(), id);
            const auto pos = it - n.next_tokens.begin();
            if (it != n.next_tokens.end() && *it == id) {
                node = n.children[static_cast<size_t>(pos)];
            } else {
                const size_t child = nodes_.size();
                n.next_tokens.insert(it, id);
                n.children.insert(n.children.begin() + pos, child);
                nodes_.emplace_back();  // may move nodes_: `n` is not used after this
                node = child;
            }
        }
        if (nodes_[node].choice >= 0) throw std::runtime_error("two choices are identical");
        nodes_[node].choice = static_cast<int>(c);
        longest_ = std::max(longest_, choices[c].size());
    }
    num_choices_ = choices.size();
}

ChoiceConstraint ChoiceConstraint::from_strings(const Tokenizer& tok,
                                                const std::vector<std::string>& choices) {
    std::vector<std::vector<int32_t>> ids;
    ids.reserve(choices.size());
    for (const std::string& s : choices) ids.push_back(tok.encode(s));
    return ChoiceConstraint(ids);
}

void ChoiceConstraint::advance(int32_t id) {
    const Node& n = nodes_[node_];
    auto it = std::lower_bound(n.next_tokens.begin(), n.next_tokens.end(), id);
    if (it == n.next_tokens.end() || *it != id)
        throw std::runtime_error("token not allowed by the choice constraint");
    node_ = n.children[static_cast<size_t>(it - n.next_tokens.begin())];
}

}  // namespace engine
