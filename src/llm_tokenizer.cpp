#include "llm_tokenizer.hpp"
#include <queue>
#include <tuple>
#include "json.hpp"
#include "llm_config.hpp"
#include "value.hpp"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <stdexcept>

namespace csy {
namespace llm {

namespace {

struct CodeRange {
    unsigned lo;
    unsigned hi;
};

#include "llm_unicode.inc"

struct DecompEntry {
    unsigned cp;
    unsigned offset;
    unsigned length;
};

struct CccEntry {
    unsigned cp;
    unsigned char cc;
};

struct ComposeEntry {
    unsigned first;
    unsigned second;
    unsigned composite;
};

#include "llm_nfc.inc"

constexpr unsigned kHangulBase = 0xAC00;
constexpr unsigned kLBase = 0x1100;
constexpr unsigned kVBase = 0x1161;
constexpr unsigned kTBase = 0x11A7;
constexpr unsigned kLCount = 19;
constexpr unsigned kVCount = 21;
constexpr unsigned kTCount = 28;
constexpr unsigned kNCount = kVCount * kTCount;
constexpr unsigned kSCount = kLCount * kNCount;

unsigned combining_class(unsigned cp) {
    if (cp < 0x300) return 0;
    std::size_t lo = 0;
    std::size_t hi = sizeof(kCcc) / sizeof(kCcc[0]);
    while (lo < hi) {
        const std::size_t mid = (lo + hi) / 2;
        if (cp < kCcc[mid].cp) hi = mid;
        else if (cp > kCcc[mid].cp) lo = mid + 1;
        else return kCcc[mid].cc;
    }
    return 0;
}

void decompose_into(unsigned cp, std::vector<unsigned>& out) {
    if (cp >= kHangulBase && cp < kHangulBase + kSCount) {
        const unsigned s = cp - kHangulBase;
        out.push_back(kLBase + s / kNCount);
        out.push_back(kVBase + (s % kNCount) / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    if (cp >= 0xC0) {
        std::size_t lo = 0;
        std::size_t hi = sizeof(kDecomp) / sizeof(kDecomp[0]);
        while (lo < hi) {
            const std::size_t mid = (lo + hi) / 2;
            if (cp < kDecomp[mid].cp) {
                hi = mid;
            } else if (cp > kDecomp[mid].cp) {
                lo = mid + 1;
            } else {
                for (unsigned k = 0; k < kDecomp[mid].length; ++k) out.push_back(kDecompPool[kDecomp[mid].offset + k]);
                return;
            }
        }
    }
    out.push_back(cp);
}

unsigned compose_pair(unsigned a, unsigned b) {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount) {
        return kHangulBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    }
    if (a >= kHangulBase && a < kHangulBase + kSCount && (a - kHangulBase) % kTCount == 0 && b > kTBase &&
        b < kTBase + kTCount) {
        return a + (b - kTBase);
    }
    std::size_t lo = 0;
    std::size_t hi = sizeof(kCompose) / sizeof(kCompose[0]);
    while (lo < hi) {
        const std::size_t mid = (lo + hi) / 2;
        const ComposeEntry& e = kCompose[mid];
        if (a < e.first || (a == e.first && b < e.second)) hi = mid;
        else if (a > e.first || b > e.second) lo = mid + 1;
        else return e.composite;
    }
    return 0;
}

template <std::size_t N>
bool in_table(const CodeRange (&table)[N], unsigned cp) {
    std::size_t lo = 0;
    std::size_t hi = N;
    while (lo < hi) {
        const std::size_t mid = (lo + hi) / 2;
        if (cp < table[mid].lo) hi = mid;
        else if (cp > table[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_letter(unsigned cp) {
    if (cp < 128) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    return in_table(kLetterRanges, cp);
}

bool is_mark(unsigned cp) {
    if (cp < 128) return false;
    return in_table(kMarkRanges, cp);
}

bool is_number(unsigned cp) {
    if (cp < 128) return cp >= '0' && cp <= '9';
    return in_table(kNumberRanges, cp);
}

bool is_space(unsigned cp) {
    if (cp < 128) return (cp >= 9 && cp <= 13) || cp == 32;
    return in_table(kSpaceRanges, cp);
}

bool is_newline(unsigned cp) { return cp == '\r' || cp == '\n'; }

bool is_letter_or_mark(unsigned cp) { return is_letter(cp) || is_mark(cp); }

bool is_other(unsigned cp) { return !is_space(cp) && !is_letter(cp) && !is_mark(cp) && !is_number(cp); }

struct CodePoint {
    unsigned cp;
    std::size_t offset;
};

std::vector<CodePoint> decode_utf8(const std::string& s) {
    std::vector<CodePoint> out;
    out.reserve(s.size());
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        unsigned cp = 0xFFFD;
        std::size_t len = 1;
        if (b < 0x80) {
            cp = b;
        } else if (b >= 0xC2 && b <= 0xDF && i + 1 < n && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
            cp = ((b & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            len = 2;
        } else if (b >= 0xE0 && b <= 0xEF && i + 2 < n && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80) {
            const unsigned v = ((b & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                               (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) {
                cp = v;
                len = 3;
            }
        } else if (b >= 0xF0 && b <= 0xF4 && i + 3 < n && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80) {
            const unsigned v = ((b & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                               ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                               (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            if (v >= 0x10000 && v <= 0x10FFFF) {
                cp = v;
                len = 4;
            }
        }
        out.push_back(CodePoint{cp, i});
        i += len;
    }
    return out;
}

std::string encode_utf8(unsigned cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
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
    return out;
}

std::string normalize_nfc(const std::string& text) {
    bool needs = false;
    for (unsigned char b : text) {
        if (b >= 0xCC) {
            needs = true;
            break;
        }
    }
    if (!needs) return text;
    const std::vector<CodePoint> cps = decode_utf8(text);
    std::vector<unsigned> decomposed;
    decomposed.reserve(cps.size() + 8);
    for (const CodePoint& c : cps) decompose_into(c.cp, decomposed);

    std::size_t i = 0;
    while (i < decomposed.size()) {
        if (combining_class(decomposed[i]) == 0) {
            ++i;
            continue;
        }
        std::size_t j = i;
        while (j < decomposed.size() && combining_class(decomposed[j]) != 0) ++j;
        std::stable_sort(decomposed.begin() + static_cast<std::ptrdiff_t>(i),
                         decomposed.begin() + static_cast<std::ptrdiff_t>(j),
                         [](unsigned a, unsigned b) { return combining_class(a) < combining_class(b); });
        i = j;
    }

    std::vector<unsigned> out;
    out.reserve(decomposed.size());
    long long starter = -1;
    for (unsigned ch : decomposed) {
        const unsigned cc = combining_class(ch);
        if (starter >= 0) {
            const bool adjacent = static_cast<std::size_t>(starter) == out.size() - 1;
            const unsigned prev = adjacent ? 0 : combining_class(out.back());
            if (adjacent || (prev != 0 && prev < cc)) {
                const unsigned composite = compose_pair(out[static_cast<std::size_t>(starter)], ch);
                if (composite != 0) {
                    out[static_cast<std::size_t>(starter)] = composite;
                    continue;
                }
            }
        }
        if (cc == 0) starter = static_cast<long long>(out.size());
        out.push_back(ch);
    }
    std::string result;
    result.reserve(text.size());
    for (unsigned cp : out) result += encode_utf8(cp);
    return result;
}

unsigned lower_ascii(unsigned cp) { return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp; }

std::size_t match_at(const std::vector<CodePoint>& c, std::size_t i) {
    const std::size_t n = c.size();
    const unsigned c0 = c[i].cp;

    if (c0 == '\'' && i + 1 < n) {
        const unsigned a = lower_ascii(c[i + 1].cp);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if (i + 2 < n) {
            const unsigned b = lower_ascii(c[i + 2].cp);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        }
    }

    if (!is_newline(c0) && !is_letter(c0) && !is_number(c0)) {
        std::size_t k = i + 1;
        if (k < n && is_letter_or_mark(c[k].cp)) {
            while (k < n && is_letter_or_mark(c[k].cp)) ++k;
            return k;
        }
    }
    if (is_letter_or_mark(c0)) {
        std::size_t k = i;
        while (k < n && is_letter_or_mark(c[k].cp)) ++k;
        return k;
    }

    if (is_number(c0)) return i + 1;

    {
        std::size_t k = i;
        if (c[k].cp == ' ') ++k;
        std::size_t m = k;
        while (m < n && is_other(c[m].cp)) ++m;
        if (m > k) {
            while (m < n && is_newline(c[m].cp)) ++m;
            return m;
        }
    }

    if (is_space(c0)) {
        std::size_t e = i;
        while (e < n && is_space(c[e].cp)) ++e;
        std::size_t last_newline = n;
        for (std::size_t p = i; p < e; ++p) {
            if (is_newline(c[p].cp)) last_newline = p;
        }
        if (last_newline != n) return last_newline + 1;
        if (e == n) return e;
        if (e - i >= 2) return e - 1;
        return e;
    }

    return i + 1;
}

}

std::string sanitize_utf8(const std::string& bytes) {
    std::string out;
    out.reserve(bytes.size());
    const std::size_t n = bytes.size();
    auto byte_at = [&](std::size_t k) { return static_cast<unsigned char>(bytes[k]); };
    std::size_t i = 0;
    while (i < n) {
        const unsigned char b = byte_at(i);
        if (b < 0x80) {
            out.push_back(static_cast<char>(b));
            ++i;
            continue;
        }
        std::size_t len = 0;
        unsigned lo2 = 0x80;
        unsigned hi2 = 0xBF;
        if (b >= 0xC2 && b <= 0xDF) {
            len = 2;
        } else if (b == 0xE0) {
            len = 3;
            lo2 = 0xA0;
        } else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) {
            len = 3;
        } else if (b == 0xED) {
            len = 3;
            hi2 = 0x9F;
        } else if (b == 0xF0) {
            len = 4;
            lo2 = 0x90;
        } else if (b >= 0xF1 && b <= 0xF3) {
            len = 4;
        } else if (b == 0xF4) {
            len = 4;
            hi2 = 0x8F;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        std::size_t k = i + 1;
        bool ok = true;
        for (std::size_t j = 1; j < len; ++j) {
            const unsigned lo = j == 1 ? lo2 : 0x80;
            const unsigned hi = j == 1 ? hi2 : 0xBF;
            if (k < n && byte_at(k) >= lo && byte_at(k) <= hi) {
                ++k;
            } else {
                ok = false;
                break;
            }
        }
        if (ok) {
            out.append(bytes, i, len);
            i += len;
        } else {
            out += "\xEF\xBF\xBD";
            i = k;
        }
    }
    return out;
}

namespace {

std::vector<unsigned> byte_code_points() {
    std::vector<int> printable;
    for (int b = '!'; b <= '~'; ++b) printable.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) printable.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) printable.push_back(b);
    std::vector<unsigned> mapped(256, 0);
    std::vector<bool> have(256, false);
    for (int b : printable) {
        mapped[static_cast<std::size_t>(b)] = static_cast<unsigned>(b);
        have[static_cast<std::size_t>(b)] = true;
    }
    unsigned next = 256;
    for (int b = 0; b < 256; ++b) {
        if (!have[static_cast<std::size_t>(b)]) mapped[static_cast<std::size_t>(b)] = next++;
    }
    return mapped;
}

}

void Tokenizer::load(const std::string& dir) {
    const std::string path = (std::filesystem::path(dir) / "tokenizer.json").string();
    load_text(read_text_file(path));
}

void Tokenizer::load_text(const std::string& text) {
    Value root = json::parse(text);
    if (root.type != Value::Dict) throw std::runtime_error("tokenizer.json is not an object");

    auto model_it = root.dict_val->find("model");
    if (model_it == root.dict_val->end() || model_it->second.type != Value::Dict) {
        throw std::runtime_error("tokenizer.json has no model section");
    }
    const Value& model = model_it->second;
    auto vocab_it = model.dict_val->find("vocab");
    auto merges_it = model.dict_val->find("merges");
    if (vocab_it == model.dict_val->end() || vocab_it->second.type != Value::Dict ||
        merges_it == model.dict_val->end() || merges_it->second.type != Value::Vec) {
        throw std::runtime_error("tokenizer.json needs model.vocab and model.merges for a byte-level BPE tokenizer");
    }

    long long max_id = -1;
    vocab_.clear();
    vocab_.reserve(vocab_it->second.dict_val->size() * 2);
    for (const auto& kv : *vocab_it->second.dict_val) {
        if (kv.second.type != Value::Int || kv.second.int_val < 0) throw std::runtime_error("tokenizer.json vocab has a bad id");
        vocab_[kv.first] = kv.second.int_val;
        max_id = std::max(max_id, kv.second.int_val);
    }

    added_.clear();
    auto added_it = root.dict_val->find("added_tokens");
    if (added_it != root.dict_val->end() && added_it->second.type == Value::Vec) {
        for (const Value& item : *added_it->second.vec_val) {
            if (item.type != Value::Dict) continue;
            auto id_it = item.dict_val->find("id");
            auto content_it = item.dict_val->find("content");
            if (id_it == item.dict_val->end() || content_it == item.dict_val->end() ||
                id_it->second.type != Value::Int || content_it->second.type != Value::Str) {
                continue;
            }
            const std::string content = *content_it->second.str_val;
            if (content.empty()) continue;
            added_.emplace_back(content, id_it->second.int_val);
            max_id = std::max(max_id, id_it->second.int_val);
        }
    }

    id_to_token_.assign(static_cast<std::size_t>(max_id + 1), std::string());
    is_added_.assign(static_cast<std::size_t>(max_id + 1), false);
    for (const auto& kv : vocab_) id_to_token_[static_cast<std::size_t>(kv.second)] = kv.first;
    for (const auto& a : added_) {
        id_to_token_[static_cast<std::size_t>(a.second)] = a.first;
        is_added_[static_cast<std::size_t>(a.second)] = true;
        vocab_[a.first] = a.second;
    }
    std::sort(added_.begin(), added_.end(),
              [](const std::pair<std::string, long long>& a, const std::pair<std::string, long long>& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.first < b.first;
              });
    for (bool& flag : added_first_byte_) flag = false;
    for (const auto& a : added_) added_first_byte_[static_cast<unsigned char>(a.first[0])] = true;

    merge_rank_.clear();
    merge_rank_.reserve(merges_it->second.vec_val->size() * 2);
    int rank = 0;
    for (const Value& m : *merges_it->second.vec_val) {
        std::string key;
        if (m.type == Value::Str) {
            key = *m.str_val;
        } else if (m.type == Value::Vec && m.vec_val->size() == 2 && (*m.vec_val)[0].type == Value::Str &&
                   (*m.vec_val)[1].type == Value::Str) {
            key = *(*m.vec_val)[0].str_val + " " + *(*m.vec_val)[1].str_val;
        } else {
            throw std::runtime_error("tokenizer.json has a bad merge entry");
        }
        merge_rank_.emplace(std::move(key), rank++);
    }

    char_to_byte_.clear();
    std::vector<unsigned> mapped = byte_code_points();
    for (int b = 0; b < 256; ++b) {
        byte_to_char_[b] = encode_utf8(mapped[static_cast<std::size_t>(b)]);
        char_to_byte_[mapped[static_cast<std::size_t>(b)]] = b;
    }
    cache_.clear();
}

long long Tokenizer::token_id(const std::string& content) const {
    auto it = vocab_.find(content);
    return it == vocab_.end() ? -1 : it->second;
}

bool Tokenizer::is_added(long long id) const {
    return id >= 0 && static_cast<std::size_t>(id) < is_added_.size() && is_added_[static_cast<std::size_t>(id)];
}

std::vector<std::string> Tokenizer::split_pieces(const std::string& text) const {
    std::vector<std::string> pieces;
    const std::vector<CodePoint> cps = decode_utf8(text);
    std::size_t i = 0;
    while (i < cps.size()) {
        const std::size_t j = match_at(cps, i);
        const std::size_t end = j < cps.size() ? cps[j].offset : text.size();
        pieces.push_back(text.substr(cps[i].offset, end - cps[i].offset));
        i = j;
    }
    return pieces;
}

void Tokenizer::encode_piece(const std::string& bytes, std::vector<long long>& out) const {
    auto cached = cache_.find(bytes);
    if (cached != cache_.end()) {
        out.insert(out.end(), cached->second.begin(), cached->second.end());
        return;
    }
    std::vector<std::string> symbols;
    symbols.reserve(bytes.size());
    for (unsigned char b : bytes) symbols.push_back(byte_to_char_[b]);
    const auto merge_rank = [&](size_t left, size_t right) {
        const auto it = merge_rank_.find(symbols[left] + " " + symbols[right]);
        return it == merge_rank_.end() ? INT_MAX : it->second;
    };
    if (symbols.size() <= 32) {
        while (symbols.size() > 1) {
            int best = INT_MAX;
            size_t at = 0;
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                const int rank = merge_rank(i, i + 1);
                if (rank < best) { best = rank; at = i; }
            }
            if (best == INT_MAX) break;
            symbols[at] += symbols[at + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(at) + 1);
        }
    } else {
        struct Link { size_t previous; size_t next; size_t revision = 0; };
        using Merge = std::tuple<int, size_t, size_t, size_t, size_t>;
        std::priority_queue<Merge, std::vector<Merge>, std::greater<Merge>> queue;
        const size_t end = symbols.size();
        std::vector<Link> links;
        links.reserve(end);
        for (size_t i = 0; i < end; ++i) links.push_back({i ? i - 1 : end, i + 1});
        const auto enqueue = [&](size_t left) {
            if (left == end || links[left].next == end) return;
            const size_t right = links[left].next;
            const int rank = merge_rank(left, right);
            if (rank != INT_MAX) queue.emplace(rank, left, right, links[left].revision, links[right].revision);
        };
        for (size_t left = 0; left + 1 < end; ++left) enqueue(left);
        while (!queue.empty()) {
            const auto [rank, left, right, left_revision, right_revision] = queue.top();
            queue.pop();
            if (links[left].next != right || links[left].revision != left_revision ||
                links[right].revision != right_revision) continue;
            symbols[left] += symbols[right];
            symbols[right].clear();
            ++links[left].revision;
            ++links[right].revision;
            links[left].next = links[right].next;
            if (links[left].next != end) links[links[left].next].previous = left;
            enqueue(links[left].previous);
            enqueue(left);
        }
        size_t count = 0;
        for (size_t at = 0; at != end; at = links[at].next) {
            if (at != count) symbols[count] = std::move(symbols[at]);
            ++count;
        }
        symbols.resize(count);
    }
    std::vector<long long> ids;
    ids.reserve(symbols.size());
    for (const std::string& s : symbols) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    out.insert(out.end(), ids.begin(), ids.end());
    if (cache_.size() < 200000) cache_.emplace(bytes, std::move(ids));
}

void Tokenizer::encode_plain(const std::string& raw, std::vector<long long>& out) const {
    const std::string text = normalize_nfc(raw);
    const std::vector<CodePoint> cps = decode_utf8(text);
    std::size_t i = 0;
    while (i < cps.size()) {
        const std::size_t j = match_at(cps, i);
        const std::size_t end = j < cps.size() ? cps[j].offset : text.size();
        encode_piece(text.substr(cps[i].offset, end - cps[i].offset), out);
        i = j;
    }
}

std::vector<long long> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<long long> out;
    if (!parse_special || added_.empty()) {
        encode_plain(text, out);
        return out;
    }
    std::size_t segment = 0;
    std::size_t i = 0;
    while (i < text.size()) {
        bool matched = false;
        if (added_first_byte_[static_cast<unsigned char>(text[i])]) {
            for (const auto& a : added_) {
                if (text.compare(i, a.first.size(), a.first) == 0) {
                    if (i > segment) encode_plain(text.substr(segment, i - segment), out);
                    out.push_back(a.second);
                    i += a.first.size();
                    segment = i;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++i;
    }
    if (segment < text.size()) encode_plain(text.substr(segment), out);
    return out;
}

std::string Tokenizer::decode_bytes(const std::vector<long long>& ids) const {
    std::string out;
    for (long long id : ids) append_decoded_bytes(id, out);
    return out;
}

void Tokenizer::append_decoded_bytes(long long id, std::string& out) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) return;
    const std::string& tok = id_to_token_[static_cast<std::size_t>(id)];
    if (is_added_[static_cast<std::size_t>(id)]) {
        out += tok;
        return;
    }
    for (const CodePoint& cp : decode_utf8(tok)) {
        auto it = char_to_byte_.find(cp.cp);
        if (it != char_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        else out += encode_utf8(cp.cp);
    }
}

std::string Tokenizer::decode(const std::vector<long long>& ids) const {
    return sanitize_utf8(decode_bytes(ids));
}

std::string Tokenizer::train(const std::vector<std::string>& texts, std::size_t vocab_size,
                             const std::vector<std::string>& special) {
    if (vocab_size < 256 + special.size()) {
        throw std::runtime_error("the vocabulary size must be at least " + std::to_string(256 + special.size()) +
                                 " (256 byte tokens plus the special tokens)");
    }
    const std::vector<unsigned> mapped = byte_code_points();
    std::vector<std::string> tokens(256);
    std::unordered_map<std::string, long long> index;
    for (int b = 0; b < 256; ++b) {
        tokens[static_cast<std::size_t>(b)] = encode_utf8(mapped[static_cast<std::size_t>(b)]);
        index[tokens[static_cast<std::size_t>(b)]] = b;
    }
    std::unordered_map<std::string, std::size_t> counts;
    for (const std::string& text : texts) {
        const std::vector<CodePoint> cps = decode_utf8(text);
        std::size_t i = 0;
        while (i < cps.size()) {
            const std::size_t j = match_at(cps, i);
            const std::size_t end = j < cps.size() ? cps[j].offset : text.size();
            ++counts[text.substr(cps[i].offset, end - cps[i].offset)];
            i = j;
        }
    }
    struct Word {
        std::vector<long long> symbols;
        std::size_t frequency;
    };
    std::vector<std::pair<std::string, std::size_t>> ordered(counts.begin(), counts.end());
    std::sort(ordered.begin(), ordered.end());
    std::vector<Word> words;
    words.reserve(ordered.size());
    for (const auto& entry : ordered) {
        Word word;
        word.frequency = entry.second;
        for (unsigned char byte : entry.first) word.symbols.push_back(byte);
        words.push_back(std::move(word));
    }
    std::vector<std::string> merges;
    const std::size_t room = vocab_size - special.size();
    while (tokens.size() < room) {
        std::unordered_map<unsigned long long, std::size_t> pairs;
        for (const Word& word : words) {
            for (std::size_t i = 0; i + 1 < word.symbols.size(); ++i) {
                const unsigned long long key = (static_cast<unsigned long long>(word.symbols[i]) << 32) |
                                               static_cast<unsigned long long>(word.symbols[i + 1]);
                pairs[key] += word.frequency;
            }
        }
        bool found = false;
        unsigned long long best_key = 0;
        std::size_t best_count = 0;
        for (const auto& entry : pairs) {
            bool better = !found || entry.second > best_count;
            if (!better && entry.second == best_count) {
                const std::size_t a1 = static_cast<std::size_t>(entry.first >> 32);
                const std::size_t b1 = static_cast<std::size_t>(entry.first & 0xffffffffULL);
                const std::size_t a0 = static_cast<std::size_t>(best_key >> 32);
                const std::size_t b0 = static_cast<std::size_t>(best_key & 0xffffffffULL);
                better = tokens[a1] != tokens[a0] ? tokens[a1] < tokens[a0] : tokens[b1] < tokens[b0];
            }
            if (better) {
                found = true;
                best_key = entry.first;
                best_count = entry.second;
            }
        }
        if (!found || best_count < 2) break;
        const long long left = static_cast<long long>(best_key >> 32);
        const long long right = static_cast<long long>(best_key & 0xffffffffULL);
        const std::string merged = tokens[static_cast<std::size_t>(left)] + tokens[static_cast<std::size_t>(right)];
        merges.push_back(tokens[static_cast<std::size_t>(left)] + " " + tokens[static_cast<std::size_t>(right)]);
        long long id;
        const auto known = index.find(merged);
        if (known == index.end()) {
            id = static_cast<long long>(tokens.size());
            tokens.push_back(merged);
            index[merged] = id;
        } else {
            id = known->second;
        }
        for (Word& word : words) {
            std::vector<long long>& symbols = word.symbols;
            std::size_t write = 0;
            for (std::size_t read = 0; read < symbols.size(); ++read) {
                if (read + 1 < symbols.size() && symbols[read] == left && symbols[read + 1] == right) {
                    symbols[write++] = id;
                    ++read;
                } else {
                    symbols[write++] = symbols[read];
                }
            }
            symbols.resize(write);
        }
    }
    DictMap vocab;
    for (std::size_t i = 0; i < tokens.size(); ++i) vocab[tokens[i]] = Value::make_int(static_cast<long long>(i));
    std::vector<Value> merge_values;
    for (const std::string& m : merges) merge_values.push_back(Value::make_str(m));
    std::vector<Value> added;
    for (std::size_t i = 0; i < special.size(); ++i) {
        DictMap item;
        item["id"] = Value::make_int(static_cast<long long>(tokens.size() + i));
        item["content"] = Value::make_str(special[i]);
        item["special"] = Value::make_bool(true);
        added.push_back(Value::make_dict(std::move(item)));
    }
    DictMap model;
    model["type"] = Value::make_str("BPE");
    model["vocab"] = Value::make_dict(std::move(vocab));
    model["merges"] = Value::make_vec(std::move(merge_values));
    DictMap root;
    root["version"] = Value::make_str("1.0");
    root["added_tokens"] = Value::make_vec(std::move(added));
    root["model"] = Value::make_dict(std::move(model));
    return json::stringify(Value::make_dict(std::move(root)), false);
}

}
}
