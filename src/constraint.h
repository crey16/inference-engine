// Constrained output: make the model answer with exactly one of a fixed list
// of choices, e.g. {" fold", " call", " raise 6"}. The engine knows nothing
// about what the choices mean; the caller supplies them.
//
// How: each choice is turned into tokens and the token sequences are stored in
// a trie (a prefix tree). At every step only the tokens that continue some
// choice are allowed; all others are masked out of the logits before
// sampling. Generation ends when a choice is complete.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tokenizer.h"

namespace engine {

class ChoiceConstraint {
public:
    // Choices given as token sequences. Throws if the list is empty, a choice
    // is empty, or two choices are identical.
    explicit ChoiceConstraint(const std::vector<std::vector<int32_t>>& choices);

    // Choices given as text, tokenized with `tok`. Each choice is tokenized on
    // its own, so a leading space belongs in the choice (" fold"), exactly as
    // the model would write it after "Action:".
    static ChoiceConstraint from_strings(const Tokenizer& tok,
                                         const std::vector<std::string>& choices);

    // Tokens that may come next. Empty once finished().
    const std::vector<int32_t>& allowed() const { return nodes_[node_].next_tokens; }

    // The tokens so far spell a complete choice. More tokens may still be
    // allowed if a longer choice starts with this one ("raise 6" and
    // "raise 60"); the caller then lets the model choose to stop.
    bool at_choice_end() const { return nodes_[node_].choice >= 0; }

    // A choice is complete and no longer choice continues it.
    bool finished() const { return at_choice_end() && allowed().empty(); }

    // Index (into the constructor's list) of the completed choice, or -1.
    int matched_choice() const { return nodes_[node_].choice; }

    // Moves along the trie. Throws if `id` is not in allowed().
    void advance(int32_t id);

    void reset() { node_ = 0; }

    // Tokens in the longest choice: an upper bound on steps needed.
    size_t longest() const { return longest_; }
    size_t num_choices() const { return num_choices_; }

private:
    // REVIEW(trie): One node per distinct prefix. children[i] is the node
    // reached by token next_tokens[i]. Choices sharing a beginning
    // (" raise 6", " raise 12") share the nodes for it, so the allowed set at
    // each step is just the current node's children.
    struct Node {
        std::vector<int32_t> next_tokens;  // sorted
        std::vector<size_t> children;      // same order as next_tokens
        int choice = -1;                   // index of the choice ending here, or -1
    };
    std::vector<Node> nodes_;  // nodes_[0] is the root (nothing generated yet)
    size_t node_ = 0;
    size_t longest_ = 0;
    size_t num_choices_ = 0;
};

}  // namespace engine
