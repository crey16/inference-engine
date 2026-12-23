#include "chat.h"

namespace engine {

// REVIEW(chat-template): Hugging Face stores this as a Jinja template:
//   {% for message in messages %}
//     {% if loop.first and messages[0]['role'] != 'system' %}
//       <|im_start|>system\n(default system message)<|im_end|>\n
//     {% endif %}
//     <|im_start|>{role}\n{content}<|im_end|>\n
//   {% endfor %}
//   {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}
// Written out by hand here rather than adding a template engine. The test
// compares the result with apply_chat_template on 12 conversations.
std::string format_chat(const std::vector<ChatMessage>& messages, bool add_generation_prompt) {
    std::string out;
    if (!messages.empty() && messages[0].role != "system")
        out += "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
               "trained by Hugging Face<|im_end|>\n";
    for (const ChatMessage& m : messages)
        out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    if (add_generation_prompt) out += "<|im_start|>assistant\n";
    return out;
}

}  // namespace engine
