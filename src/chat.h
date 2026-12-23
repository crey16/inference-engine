// Chat format for instruction-tuned models.
//
// An instruct model is trained on conversations laid out in one exact text
// format; prompts must use the same format or answers get much worse.
// SmolLM2-Instruct uses "ChatML":
//
//   <|im_start|>system
//   You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
//   <|im_start|>user
//   Hello!<|im_end|>
//   <|im_start|>assistant
//
// The model then writes the assistant's reply and ends it with <|im_end|>,
// which is its end-of-text token, so generation stops there.
#pragma once

#include <string>
#include <vector>

namespace engine {

struct ChatMessage {
    std::string role;     // "system", "user" or "assistant"
    std::string content;
};

// The SmolLM2-Instruct template (from its tokenizer_config.json). If the
// first message is not a system message, SmolLM2's default system message is
// added. With add_generation_prompt, ends with "<|im_start|>assistant\n" so
// the model's next tokens are the assistant's reply.
std::string format_chat(const std::vector<ChatMessage>& messages,
                        bool add_generation_prompt = true);

}  // namespace engine
