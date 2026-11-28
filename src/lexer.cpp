#include "lexer.hpp"
#include "resource.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace csy {

const std::string* intern_file(const std::string& path) {
    static std::mutex mutex;
    static std::unordered_set<std::string> table;
    std::lock_guard<std::mutex> lock(mutex);
    return &*table.insert(path).first;
}

const std::string& Token::file() const {
    static const std::string unknown = "<unknown>";
    return file_ptr ? *file_ptr : unknown;
}

std::string Token::loc() const {
    return file() + ":" + std::to_string(line) + ":" + std::to_string(col);
}

const std::string& NodeTok::file() const {
    static const std::string unknown = "<unknown>";
    return file_ptr ? *file_ptr : unknown;
}

std::string NodeTok::loc() const {
    return file() + ":" + std::to_string(line) + ":" + std::to_string(col);
}

std::string Token::type_name() const {
    return token_type_name(type);
}

std::string token_type_name(TokenType t) {
    switch (t) {
        case TokenType::INT:     return "INT";
        case TokenType::FLOAT:   return "FLOAT";
        case TokenType::STRING:  return "STRING";
        case TokenType::IDENT:   return "IDENT";
        case TokenType::KW_INC:  return "#inc";
        case TokenType::KW_CONNECT: return "#connect";
        case TokenType::KW_EXPLAIN: return "#explain";
        case TokenType::KW_FUNC: return "func";
        case TokenType::KW_IF:   return "if";
        case TokenType::KW_ELIF: return "orf";
        case TokenType::KW_ELSE: return "else";
        case TokenType::KW_WHILE:return "while";
        case TokenType::KW_FOR:  return "for";
        case TokenType::KW_IN:   return "in";
        case TokenType::KW_THRU: return "thru";
        case TokenType::KW_RT:   return "rt";
        case TokenType::KW_USING:return "using";
        case TokenType::KW_AS:   return "as";
        case TokenType::KW_NONE: return "none";
        case TokenType::KW_TRUE: return "true";
        case TokenType::KW_FALSE:return "false";
        case TokenType::SEMI:    return ";";
        case TokenType::COLON:   return ":";
        case TokenType::DOT:     return ".";
        case TokenType::DCOLON:  return "::";
        case TokenType::COMMA:   return ",";
        case TokenType::LPAREN:  return "(";
        case TokenType::RPAREN:  return ")";
        case TokenType::LBRACKET:return "[";
        case TokenType::RBRACKET:return "]";
        case TokenType::LBRACE:  return "{";
        case TokenType::RBRACE:  return "}";
        case TokenType::KW_CLASS:return "class";
        case TokenType::KW_STOP: return "stop";
        case TokenType::KW_SKIP: return "skip";
        case TokenType::KW_EXTENDS: return "extends";
        case TokenType::KW_TRY:  return "try";
        case TokenType::KW_CATCH:return "catch";
        case TokenType::EXT:     return "::ext";
        case TokenType::ASSIGN:  return "=";
        case TokenType::PLUS:    return "+";
        case TokenType::MINUS:   return "-";
        case TokenType::STAR:    return "*";
        case TokenType::SLASH:   return "/";
        case TokenType::PERCENT: return "%";
        case TokenType::PLUS_EQ: return "+=";
        case TokenType::STAR_EQ: return "*=";
        case TokenType::SLASH_EQ: return "/=";
        case TokenType::PERCENT_EQ: return "%=";
        case TokenType::MINUS_EQ:return "-=";
        case TokenType::GT:      return ">";
        case TokenType::LT:      return "<";
        case TokenType::GE:      return ">=";
        case TokenType::LE:      return "<=";
        case TokenType::EQ:      return "==";
        case TokenType::NEQ:     return "!=";
        case TokenType::AND:     return "&&";
        case TokenType::OR:      return "||";
        case TokenType::NOT:     return "!";
        case TokenType::STARSTAR: return "**";
        case TokenType::SLASHSLASH: return "//";
        case TokenType::AMP:     return "&";
        case TokenType::PIPE:    return "|";
        case TokenType::CARET:   return "^";
        case TokenType::TILDE:   return "~";
        case TokenType::SHL:     return "<<";
        case TokenType::SHR:     return ">>";
        case TokenType::QUESTION: return "?";
        case TokenType::ARROW:   return "=>";
        case TokenType::END_OF_FILE: return "EOF";
        default: return "?";
    }
}

static const std::unordered_map<std::string, TokenType> kKeywords = {
    {"func", TokenType::KW_FUNC},
    {"if",   TokenType::KW_IF},
    {"orf",  TokenType::KW_ELIF},
    {"else", TokenType::KW_ELSE},
    {"while",TokenType::KW_WHILE},
    {"for",  TokenType::KW_FOR},
    {"in",   TokenType::KW_IN},
    {"thru", TokenType::KW_THRU},
    {"class",TokenType::KW_CLASS},
    {"stop", TokenType::KW_STOP},
    {"skip", TokenType::KW_SKIP},
    {"extends", TokenType::KW_EXTENDS},
    {"try",  TokenType::KW_TRY},
    {"catch",TokenType::KW_CATCH},
    {"rt",   TokenType::KW_RT},
    {"using",TokenType::KW_USING},
    {"as",   TokenType::KW_AS},
    {"none", TokenType::KW_NONE},
    {"true", TokenType::KW_TRUE},
    {"false",TokenType::KW_FALSE},
};

bool is_keyword(const std::string& word) { return kKeywords.count(word) != 0; }

int& fstring_depth() {
    static thread_local int depth = 0;
    return depth;
}

struct FStringDepthGuard {
    FStringDepthGuard() { ++fstring_depth(); }
    ~FStringDepthGuard() { --fstring_depth(); }
};

class LexerImpl {
public:
    LexerImpl(const std::string& src, const std::string& file)
        : src_(src), file_(file), file_ptr_(intern_file(file)), last_block_close_(src.rfind("*#")) {
        tokens_.reserve(std::min<size_t>(src.size() / 4 + 16, 4u * 1000u * 1000u));
    }

    LexResult run() {
        LexResult result;
        try {
            if (src_.size() >= 3 && static_cast<unsigned char>(src_[0]) == 0xEF &&
                static_cast<unsigned char>(src_[1]) == 0xBB && static_cast<unsigned char>(src_[2]) == 0xBF) {
                pos_ = 3;
            }
            while (pos_ < src_.size()) {
                char c = src_[pos_];
                if (c == '\n') {
                    line_++;
                    col_ = 1;
                    pos_++;
                    continue;
                }
                if (c == ' ' || c == '\t' || c == '\r') {
                    pos_++;
                    col_++;
                    continue;
                }
                if (c == '#') {
                    if (src_.compare(pos_, 2, "#*") == 0 && (pos_ + 2 >= src_.size() || std::isspace(static_cast<unsigned char>(src_[pos_ + 2]))) &&
                        last_block_close_ != std::string::npos && last_block_close_ >= pos_ + 2) {
                        skip_block_comment();
                        continue;
                    }
                    if (src_.compare(pos_, 4, "#inc") == 0 && !ident_char_at(pos_ + 4)) {
                        emit(TokenType::KW_INC, "#inc");
                        pos_ += 4;
                        col_ += 4;
                        continue;
                    }
                    if (src_.compare(pos_, 8, "#connect") == 0 && !ident_char_at(pos_ + 8)) {
                        emit(TokenType::KW_CONNECT, "#connect");
                        pos_ += 8;
                        col_ += 8;
                        continue;
                    }
                    if (src_.compare(pos_, 8, "#explain") == 0 && !ident_char_at(pos_ + 8)) {
                        emit(TokenType::KW_EXPLAIN, "#explain");
                        pos_ += 8;
                        col_ += 8;
                        continue;
                    }
                    while (pos_ < src_.size() && src_[pos_] != '\n') {
                        pos_++;
                    }
                    continue;
                }
                if (std::isdigit(static_cast<unsigned char>(c))) {
                    lexNumber();
                    continue;
                }
                if ((c == 'r' || c == 'f') && (peek(1) == '"' || peek(1) == '\'')) {
                    const char quote = peek(1);
                    pos_++; col_++;
                    lexQuoted(quote, c == 'r', c == 'f');
                    continue;
                }
                if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                    lexIdent();
                    continue;
                }
                if (c == '"' || c == '\'') {
                    lexQuoted(c, false, false);
                    continue;
                }
                if (c == ':' && pos_ + 5 <= src_.size() && src_.compare(pos_, 5, "::ext") == 0 &&
                    !ident_char_at(pos_ + 5)) {
                    emit(TokenType::EXT, "::ext");
                    pos_ += 5;
                    col_ += 5;
                    continue;
                }
                if (c == ':' && pos_ + 1 < src_.size() && src_[pos_ + 1] == ':') {
                    emit(TokenType::DCOLON, "::");
                    pos_ += 2;
                    col_ += 2;
                    continue;
                }
                if (c == ':') {
                    emit(TokenType::COLON, ":");
                    pos_++; col_++;
                    continue;
                }
                if (c == ';') { emit(TokenType::SEMI, ";"); pos_++; col_++; continue; }
                if (c == '.') { emit(TokenType::DOT, "."); pos_++; col_++; continue; }
                if (c == ',') { emit(TokenType::COMMA, ","); pos_++; col_++; continue; }
                if (c == '(') { emit(TokenType::LPAREN, "("); pos_++; col_++; continue; }
                if (c == ')') { emit(TokenType::RPAREN, ")"); pos_++; col_++; continue; }
                if (c == '[') { emit(TokenType::LBRACKET, "["); pos_++; col_++; continue; }
                if (c == ']') { emit(TokenType::RBRACKET, "]"); pos_++; col_++; continue; }
                if (c == '{') { emit(TokenType::LBRACE, "{"); pos_++; col_++; continue; }
                if (c == '}') { emit(TokenType::RBRACE, "}"); pos_++; col_++; continue; }
                if (c == '+') {
                    if (peek(1) == '=') { emit(TokenType::PLUS_EQ, "+="); pos_+=2; col_+=2; }
                    else { emit(TokenType::PLUS, "+"); pos_++; col_++; }
                    continue;
                }
                if (c == '-') {
                    if (peek(1) == '=') { emit(TokenType::MINUS_EQ, "-="); pos_+=2; col_+=2; }
                    else { emit(TokenType::MINUS, "-"); pos_++; col_++; }
                    continue;
                }
                if (c == '*') {
                    if (peek(1) == '*') { emit(TokenType::STARSTAR, "**"); pos_+=2; col_+=2; }
                    else if (peek(1) == '=') { emit(TokenType::STAR_EQ, "*="); pos_+=2; col_+=2; }
                    else { emit(TokenType::STAR, "*"); pos_++; col_++; }
                    continue;
                }
                if (c == '/') {
                    if (peek(1) == '/') { emit(TokenType::SLASHSLASH, "//"); pos_+=2; col_+=2; }
                    else if (peek(1) == '=') { emit(TokenType::SLASH_EQ, "/="); pos_+=2; col_+=2; }
                    else { emit(TokenType::SLASH, "/"); pos_++; col_++; }
                    continue;
                }
                if (c == '%') {
                    if (peek(1) == '=') { emit(TokenType::PERCENT_EQ, "%="); pos_+=2; col_+=2; }
                    else { emit(TokenType::PERCENT, "%"); pos_++; col_++; }
                    continue;
                }
                if (c == '=') {
                    if (peek(1) == '>') { emit(TokenType::ARROW, "=>"); pos_+=2; col_+=2; }
                    else if (peek(1) == '=') { emit(TokenType::EQ, "=="); pos_+=2; col_+=2; }
                    else { emit(TokenType::ASSIGN, "="); pos_++; col_++; }
                    continue;
                }
                if (c == '!') {
                    if (peek(1) == '=') { emit(TokenType::NEQ, "!="); pos_+=2; col_+=2; }
                    else { emit(TokenType::NOT, "!"); pos_++; col_++; }
                    continue;
                }
                if (c == '>') {
                    if (peek(1) == '>') { emit(TokenType::SHR, ">>"); pos_+=2; col_+=2; }
                    else if (peek(1) == '=') { emit(TokenType::GE, ">="); pos_+=2; col_+=2; }
                    else { emit(TokenType::GT, ">"); pos_++; col_++; }
                    continue;
                }
                if (c == '<') {
                    if (peek(1) == '<') { emit(TokenType::SHL, "<<"); pos_+=2; col_+=2; }
                    else if (peek(1) == '=') { emit(TokenType::LE, "<="); pos_+=2; col_+=2; }
                    else { emit(TokenType::LT, "<"); pos_++; col_++; }
                    continue;
                }
                if (c == '&') {
                    if (peek(1) == '&') { emit(TokenType::AND, "&&"); pos_+=2; col_+=2; }
                    else { emit(TokenType::AMP, "&"); pos_++; col_++; }
                    continue;
                }
                if (c == '|') {
                    if (peek(1) == '|') { emit(TokenType::OR, "||"); pos_+=2; col_+=2; }
                    else { emit(TokenType::PIPE, "|"); pos_++; col_++; }
                    continue;
                }
                if (c == '^') { emit(TokenType::CARET, "^"); pos_++; col_++; continue; }
                if (c == '~') { emit(TokenType::TILDE, "~"); pos_++; col_++; continue; }
                if (c == '?') { emit(TokenType::QUESTION, "?"); pos_++; col_++; continue; }
                throw std::runtime_error(describe_byte(c));
            }
            emit(TokenType::END_OF_FILE, "<eof>");
            result.ok = true;
        } catch (const std::runtime_error& e) {
            result.ok = false;
            result.tokens.clear();
            Token err;
            err.type = TokenType::END_OF_FILE;
            err.text = e.what();
            err.file_ptr = file_ptr_;
            err.line = error_line_ > 0 ? error_line_ : line_;
            err.col = error_line_ > 0 ? error_col_ : col_;
            result.tokens.push_back(err);
        }
        return result;
    }

private:
    const std::string& src_;
    const std::string& file_;
    const std::string* file_ptr_;
    size_t pos_ = 0;
    int line_ = 1;
    int col_ = 1;
    size_t last_block_close_ = std::string::npos;
    int error_line_ = 0;
    int error_col_ = 0;

    static int hex_digit(char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        return -1;
    }

    bool read_hex_escape(size_t digits, long long& value) const {
        if (pos_ + 2 + digits > src_.size()) return false;
        value = 0;
        for (size_t k = 0; k < digits; k++) {
            const int d = hex_digit(src_[pos_ + 2 + k]);
            if (d < 0) return false;
            value = value * 16 + d;
        }
        return true;
    }

    static void append_utf8(std::string& out, long long cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool ident_char_at(size_t p) const {
        if (p >= src_.size()) return false;
        const unsigned char ch = static_cast<unsigned char>(src_[p]);
        return std::isalnum(ch) || ch == '_';
    }

    static std::string describe_byte(char c) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u >= 0x20 && u < 0x7f) {
            return std::string("unexpected character '") + c + "'";
        }
        static const char* hex = "0123456789abcdef";
        std::string out = "unexpected byte 0x";
        out += hex[u >> 4];
        out += hex[u & 15];
        out += u >= 0x80 ? " (non-ASCII text is only allowed inside comments and strings)"
                         : " (control character)";
        return out;
    }

    void count_token() {
        if (tokens_.size() >= kMaxTokensPerFile) {
            throw std::runtime_error("file has more than " + std::to_string(kMaxTokensPerFile) +
                                     " tokens - split it into smaller source files");
        }
        if ((tokens_.size() & 0x3fff) == 0x3fff) res::check("lexing");
        if (tokens_.size() == tokens_.capacity()) {
            const size_t grown = tokens_.capacity() + tokens_.capacity() / 2 + 1024;
            res::require_headroom("lexing", static_cast<uint64_t>(grown) * sizeof(Token));
            tokens_.reserve(grown);
        }
    }

    char peek(int ahead) const {
        size_t p = pos_ + ahead;
        if (p >= src_.size()) return '\0';
        return src_[p];
    }

    void emit(TokenType t, std::string text) {
        count_token();
        Token tok(t, std::move(text), file_ptr_, line_, col_);
        tokens_.push_back(std::move(tok));
    }


    void lexIdent() {
        int start_line = line_;
        int start_col = col_;
        size_t start = pos_;
        while (pos_ < src_.size() &&
               (std::isalnum(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_')) {
            pos_++; col_++;
        }
        std::string ident = src_.substr(start, pos_ - start);
        count_token();
        auto it = kKeywords.find(ident);
        TokenType t = (it != kKeywords.end()) ? it->second : TokenType::IDENT;
        if (t == TokenType::IDENT) {
            if (ident == "and") t = TokenType::AND;
            else if (ident == "or") t = TokenType::OR;
            else if (ident == "not") t = TokenType::NOT;
        }
        Token tok(t, std::move(ident), file_ptr_, start_line, start_col);
        tokens_.push_back(std::move(tok));
    }

    void skip_block_comment() {
        const int start_line = line_;
        const int start_col = col_;
        pos_ += 2;
        col_ += 2;
        while (pos_ < src_.size()) {
            if (src_[pos_] == '*' && peek(1) == '#') {
                pos_ += 2;
                col_ += 2;
                return;
            }
            if (src_[pos_] == '\n') { line_++; col_ = 1; }
            else col_++;
            pos_++;
        }
        error_line_ = start_line;
        error_col_ = start_col;
        throw std::runtime_error("unterminated block comment (the '#*' opened here is never closed with '*#')");
    }

    static int digit_value(char ch, int base) {
        const int d = hex_digit(ch);
        return (d >= 0 && d < base) ? d : -1;
    }

    void lexNumber() {
        const int start_line = line_;
        const int start_col = col_;
        if (src_[pos_] == '0' && pos_ + 1 < src_.size()) {
            const char marker = src_[pos_ + 1];
            const int base = (marker == 'x' || marker == 'X') ? 16
                           : (marker == 'b' || marker == 'B') ? 2
                           : (marker == 'o' || marker == 'O') ? 8 : 0;
            if (base != 0) {
                pos_ += 2;
                col_ += 2;
                unsigned long long value = 0;
                bool overflow = false;
                size_t digits = 0;
                while (pos_ < src_.size()) {
                    const char ch = src_[pos_];
                    if (ch == '_' && digits > 0 && pos_ + 1 < src_.size() && digit_value(src_[pos_ + 1], base) >= 0) {
                        pos_++; col_++;
                        continue;
                    }
                    const int d = digit_value(ch, base);
                    if (d < 0) break;
                    if (value > (std::numeric_limits<unsigned long long>::max() - static_cast<unsigned>(d)) / static_cast<unsigned>(base)) overflow = true;
                    else value = value * static_cast<unsigned>(base) + static_cast<unsigned>(d);
                    digits++; pos_++; col_++;
                }
                if (digits == 0) {
                    error_line_ = start_line;
                    error_col_ = start_col;
                    throw std::runtime_error("malformed number literal: there are no digits after the prefix");
                }
                std::string text = overflow ? std::string("99999999999999999999") : std::to_string(value);
                count_token();
                tokens_.push_back(Token(TokenType::INT, std::move(text), file_ptr_, start_line, start_col));
                return;
            }
        }
        std::string num;
        bool is_float = false;
        auto digits = [&]() {
            while (pos_ < src_.size()) {
                const char ch = src_[pos_];
                if (std::isdigit(static_cast<unsigned char>(ch))) { num.push_back(ch); pos_++; col_++; continue; }
                if (ch == '_' && !num.empty() && std::isdigit(static_cast<unsigned char>(num.back())) &&
                    pos_ + 1 < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_ + 1]))) {
                    pos_++; col_++;
                    continue;
                }
                break;
            }
        };
        digits();
        if (pos_ + 1 < src_.size() && src_[pos_] == '.' && std::isdigit(static_cast<unsigned char>(src_[pos_ + 1]))) {
            is_float = true;
            num.push_back('.');
            pos_++; col_++;
            digits();
            if (pos_ + 1 < src_.size() && src_[pos_] == '.' && std::isdigit(static_cast<unsigned char>(src_[pos_ + 1]))) {
                throw std::runtime_error("malformed number literal - too many decimal points");
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            size_t p = pos_ + 1;
            if (p < src_.size() && (src_[p] == '+' || src_[p] == '-')) p++;
            if (p < src_.size() && std::isdigit(static_cast<unsigned char>(src_[p]))) {
                is_float = true;
                num.push_back('e');
                if (src_[pos_ + 1] == '+' || src_[pos_ + 1] == '-') num.push_back(src_[pos_ + 1]);
                col_ += static_cast<int>(p - pos_);
                pos_ = p;
                digits();
            }
        }
        count_token();
        tokens_.push_back(Token(is_float ? TokenType::FLOAT : TokenType::INT, std::move(num), file_ptr_, start_line, start_col));
    }

    void lex_escape(std::string& value) {
        const char n = src_[pos_ + 1];
        switch (n) {
            case 'n': value.push_back('\n'); break;
            case 't': value.push_back('\t'); break;
            case 'r': value.push_back('\r'); break;
            case '\\': value.push_back('\\'); break;
            case '"': value.push_back('"'); break;
            case '\'': value.push_back('\''); break;
            case '0': value.push_back('\0'); break;
            case 'x': case 'u': case 'U': {
                const size_t digits = n == 'x' ? 2 : n == 'u' ? 4 : 8;
                long long code = 0;
                if (read_hex_escape(digits, code) && code <= 0x10FFFF && !(code >= 0xD800 && code <= 0xDFFF)) {
                    if (n == 'x') value.push_back(static_cast<char>(code));
                    else append_utf8(value, code);
                    pos_ += 2 + digits;
                    col_ += static_cast<int>(2 + digits);
                    return;
                }
                error_line_ = line_;
                error_col_ = col_;
                throw std::runtime_error(std::string("invalid \\") + n + " escape: expected " +
                                         std::to_string(digits) + " hex digits" +
                                         (n == 'x' ? "" : " forming a valid Unicode code point"));
            }
            default: value.push_back('\\'); value.push_back(n); break;
        }
        pos_ += 2;
        if (n == '\n') { line_++; col_ = 1; } else { col_ += 2; }
    }

    struct FPart {
        bool is_expr = false;
        std::string text;
        std::string spec;
        bool has_spec = false;
    };

    void push_tok(TokenType t, const std::string& text, int line, int col) {
        count_token();
        tokens_.push_back(Token(t, text, file_ptr_, line, col));
    }

    FPart read_fstring_expr(int start_line, int start_col) {
        pos_++; col_++;
        std::string expr;
        int depth = 0;
        bool closed = false;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_];
            if (ch == '"' || ch == '\'') {
                expr.push_back(ch);
                pos_++; col_++;
                while (pos_ < src_.size() && src_[pos_] != ch) {
                    if (src_[pos_] == '\\' && pos_ + 1 < src_.size()) {
                        expr.push_back(src_[pos_]);
                        pos_++; col_++;
                    }
                    if (src_[pos_] == '\n') { line_++; col_ = 1; } else col_++;
                    expr.push_back(src_[pos_]);
                    pos_++;
                }
                if (pos_ < src_.size()) { expr.push_back(ch); pos_++; col_++; }
                continue;
            }
            if (ch == '(' || ch == '[' || ch == '{') depth++;
            else if (ch == ')' || ch == ']') depth--;
            else if (ch == '}') {
                if (depth == 0) { closed = true; break; }
                depth--;
            }
            if (ch == '\n') { line_++; col_ = 1; } else col_++;
            expr.push_back(ch);
            pos_++;
        }
        if (!closed) {
            error_line_ = start_line;
            error_col_ = start_col;
            throw std::runtime_error("unterminated '{' in an f-string (every '{' needs a matching '}')");
        }
        pos_++; col_++;
        FPart part;
        part.is_expr = true;
        int level = 0;
        char quote = 0;
        size_t split = std::string::npos;
        for (size_t i = 0; i < expr.size(); i++) {
            const char ch = expr[i];
            if (quote) {
                if (ch == '\\') i++;
                else if (ch == quote) quote = 0;
                continue;
            }
            if (ch == '"' || ch == '\'') { quote = ch; continue; }
            if (ch == '(' || ch == '[' || ch == '{') level++;
            else if (ch == ')' || ch == ']' || ch == '}') level--;
            else if (ch == ':' && level == 0 && (i + 1 >= expr.size() || expr[i + 1] != ':') && (i == 0 || expr[i - 1] != ':')) {
                split = i;
                break;
            }
        }
        if (split != std::string::npos) {
            part.text = expr.substr(0, split);
            part.spec = expr.substr(split + 1);
            part.has_spec = true;
        } else {
            part.text = expr;
        }
        return part;
    }

    void emit_fstring(const std::vector<FPart>& parts, int line, int col) {
        push_tok(TokenType::LPAREN, "(", line, col);
        if (parts.empty()) push_tok(TokenType::STRING, "", line, col);
        for (size_t i = 0; i < parts.size(); i++) {
            if (i > 0) push_tok(TokenType::PLUS, "+", line, col);
            const FPart& part = parts[i];
            if (!part.is_expr) {
                push_tok(TokenType::STRING, part.text, line, col);
                continue;
            }
            if (fstring_depth() >= 32) {
                error_line_ = line;
                error_col_ = col;
                throw std::runtime_error("f-strings are nested more than 32 levels deep");
            }
            FStringDepthGuard guard;
            LexResult sub = lex(part.text, file_);
            if (!sub.ok) {
                error_line_ = line;
                error_col_ = col;
                const std::string inner = sub.tokens.empty() ? std::string("cannot read it") : sub.tokens[0].text;
                const std::string prefix = "bad expression inside an f-string: ";
                if (inner.compare(0, prefix.size(), prefix) == 0) throw std::runtime_error(inner);
                throw std::runtime_error(prefix + inner);
            }
            if (!sub.tokens.empty() && sub.tokens.back().type == TokenType::END_OF_FILE) sub.tokens.pop_back();
            if (sub.tokens.empty()) {
                error_line_ = line;
                error_col_ = col;
                throw std::runtime_error("empty expression inside an f-string");
            }
            push_tok(TokenType::IDENT, part.has_spec ? "__fspec" : "__fstr", line, col);
            push_tok(TokenType::LPAREN, "(", line, col);
            for (auto& t : sub.tokens) push_tok(t.type, t.text, line, col);
            if (part.has_spec) {
                push_tok(TokenType::COMMA, ",", line, col);
                push_tok(TokenType::STRING, part.spec, line, col);
            }
            push_tok(TokenType::RPAREN, ")", line, col);
        }
        push_tok(TokenType::RPAREN, ")", line, col);
    }

    void lexQuoted(char quote, bool raw, bool fmt) {
        const int start_line = line_;
        const int start_col = raw || fmt ? col_ - 1 : col_;
        pos_++; col_++;
        std::string value;
        std::vector<FPart> parts;
        bool closed = false;
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == quote) { closed = true; break; }
            if (c == '\\' && pos_ + 1 < src_.size()) {
                if (raw) {
                    value.push_back(c);
                    value.push_back(src_[pos_ + 1]);
                    if (src_[pos_ + 1] == '\n') { line_++; col_ = 1; } else col_ += 2;
                    pos_ += 2;
                    continue;
                }
                lex_escape(value);
                continue;
            }
            if (fmt && c == '{') {
                if (peek(1) == '{') { value.push_back('{'); pos_ += 2; col_ += 2; continue; }
                if (!value.empty()) {
                    FPart lit;
                    lit.text = value;
                    parts.push_back(lit);
                    value.clear();
                }
                parts.push_back(read_fstring_expr(start_line, start_col));
                continue;
            }
            if (fmt && c == '}') {
                if (peek(1) == '}') { value.push_back('}'); pos_ += 2; col_ += 2; continue; }
                error_line_ = line_;
                error_col_ = col_;
                throw std::runtime_error("single '}' in an f-string; write '}}' for a literal brace");
            }
            if (c == '\n') { line_++; col_ = 1; } else col_++;
            value.push_back(c);
            pos_++;
        }
        if (!closed) {
            error_line_ = start_line;
            error_col_ = start_col;
            throw std::runtime_error(std::string("unterminated string literal (the string opened here is never closed with a ") +
                                     (quote == '"' ? "double" : "single") + " quote)");
        }
        pos_++; col_++;
        if (!fmt) {
            count_token();
            tokens_.push_back(Token(TokenType::STRING, std::move(value), file_ptr_, start_line, start_col));
            return;
        }
        if (!value.empty()) {
            FPart lit;
            lit.text = value;
            parts.push_back(lit);
        }
        emit_fstring(parts, start_line, start_col);
    }


public:
    std::vector<Token> tokens_;
};

LexResult lex(const std::string& source, const std::string& file) {
    LexerImpl impl(source, file);
    LexResult r = impl.run();
    if (r.ok) {
        r.tokens = std::move(impl.tokens_);
    }
    return r;
}

}