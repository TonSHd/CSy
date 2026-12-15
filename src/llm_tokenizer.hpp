#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace csy {
namespace llm {

class Tokenizer {
public:
    void load(const std::string& dir);
    void load_text(const std::string& text);

    std::vector<long long> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<long long>& ids) const;
    std::string decode_bytes(const std::vector<long long>& ids) const;
    void append_decoded_bytes(long long id, std::string& out) const;
    std::vector<std::string> split_pieces(const std::string& text) const;
    static std::string train(const std::vector<std::string>& texts, std::size_t vocab_size,
                             const std::vector<std::string>& special);

    long long token_id(const std::string& content) const;
    std::size_t vocab_size() const { return id_to_token_.size(); }
    bool is_added(long long id) const;

private:
    void encode_plain(const std::string& text, std::vector<long long>& out) const;
    void encode_piece(const std::string& bytes, std::vector<long long>& out) const;

    std::unordered_map<std::string, long long> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_rank_;
    std::vector<std::pair<std::string, long long>> added_;
    std::vector<bool> is_added_;
    std::string byte_to_char_[256];
    std::unordered_map<unsigned, int> char_to_byte_;
    bool added_first_byte_[256] = {false};
    mutable std::unordered_map<std::string, std::vector<long long>> cache_;
};

std::string sanitize_utf8(const std::string& bytes);

}
}
