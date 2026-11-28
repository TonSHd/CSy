#include "regex_engine.hpp"

#include <algorithm>
#include <stdexcept>

namespace csy {

namespace {

constexpr std::size_t kMaxPattern = 10000;
constexpr std::size_t kMaxProgram = 200000;
constexpr int kMaxRepeat = 1000;
constexpr int kMaxDepth = 100;
constexpr int kMaxGroups = 99;
constexpr std::uint32_t kLastCp = 0x10FFFF;

struct RegexError : std::runtime_error {
    explicit RegexError(const std::string& m) : std::runtime_error(m) {}
};

std::uint32_t decode_at(const std::string& s, std::size_t i, int& len) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        len = 1;
        return c;
    }
    int need = 0;
    std::uint32_t cp = 0;
    if (c >= 0xC2 && c < 0xE0) { need = 1; cp = c & 0x1F; }
    else if (c >= 0xE0 && c < 0xF0) { need = 2; cp = c & 0x0F; }
    else if (c >= 0xF0 && c < 0xF5) { need = 3; cp = c & 0x07; }
    else { len = 1; return c; }
    if (i + static_cast<std::size_t>(need) >= s.size()) {
        len = 1;
        return c;
    }
    for (int k = 1; k <= need; k++) {
        const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
        if ((cc & 0xC0) != 0x80) {
            len = 1;
            return c;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    len = need + 1;
    return cp;
}

bool is_word_cp(std::uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || cp == '_';
}

using RangeList = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

void normalize(RangeList& r) {
    std::sort(r.begin(), r.end());
    RangeList out;
    for (const auto& p : r) {
        if (!out.empty() && p.first <= out.back().second + 1) out.back().second = std::max(out.back().second, p.second);
        else out.push_back(p);
    }
    r = std::move(out);
}

RangeList complement(RangeList r) {
    normalize(r);
    RangeList out;
    std::uint32_t next = 0;
    bool open = true;
    for (const auto& p : r) {
        if (p.first > next) out.emplace_back(next, p.first - 1);
        if (p.second >= kLastCp) {
            open = false;
            break;
        }
        next = p.second + 1;
    }
    if (open) out.emplace_back(next, kLastCp);
    return out;
}

RangeList digit_set() { return {{'0', '9'}}; }
RangeList word_set() { return {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}; }
RangeList space_set() {
    return {{9, 13}, {32, 32}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029},
            {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}, {0xFEFF, 0xFEFF}};
}

struct Node;
using NodePtr = std::unique_ptr<Node>;

struct Node {
    enum Kind { Empty, Char, Any, Class, Cat, Alt, Repeat, Group, Bol, Eol, WordB, NotWordB } kind = Empty;
    std::uint32_t cp = 0;
    int cls = 0;
    int min = 0;
    int max = 0;
    bool greedy = true;
    int group = -1;
    std::vector<NodePtr> kids;
};

NodePtr make(Node::Kind k) {
    auto n = std::make_unique<Node>();
    n->kind = k;
    return n;
}

}

class RegexCompiler {
public:
    RegexCompiler(const std::string& pattern, Regex& out) : pat_(pattern), out_(out) {}

    void run() {
        if (pat_.size() > kMaxPattern) throw RegexError("the pattern is longer than " + std::to_string(kMaxPattern) + " characters");
        NodePtr root = parse_alt(0);
        if (pos_ < pat_.size()) {
            if (pat_[pos_] == ')') throw RegexError("unmatched ')'");
            throw RegexError("unexpected character in the pattern");
        }
        out_.groups_ = groups_;
        emit(*root);
        push({Regex::Op::Save, 1, 0});
        push({Regex::Op::Match, 0, 0});
        std::size_t i = 0;
        while (i < out_.prog_.size() && out_.prog_[i].op == Regex::Op::Save) ++i;
        out_.anchored_start_ = i < out_.prog_.size() && out_.prog_[i].op == Regex::Op::Bol;
    }

private:
    const std::string& pat_;
    Regex& out_;
    std::size_t pos_ = 0;
    int groups_ = 0;

    bool at_end() const { return pos_ >= pat_.size(); }
    char peek() const { return pat_[pos_]; }

    std::uint32_t next_cp() {
        int len = 1;
        const std::uint32_t cp = decode_at(pat_, pos_, len);
        pos_ += static_cast<std::size_t>(len);
        return cp;
    }

    int push(Regex::Inst in) {
        if (out_.prog_.size() >= kMaxProgram) throw RegexError("the pattern is too large once repeats are expanded");
        out_.prog_.push_back(in);
        return static_cast<int>(out_.prog_.size()) - 1;
    }

    int add_class(RangeList r) {
        normalize(r);
        Regex::CharClass c;
        c.ranges = std::move(r);
        out_.classes_.push_back(std::move(c));
        return static_cast<int>(out_.classes_.size()) - 1;
    }

    NodePtr parse_alt(int depth) {
        if (depth > kMaxDepth) throw RegexError("the pattern is nested too deeply");
        std::vector<NodePtr> branches;
        branches.push_back(parse_cat(depth));
        while (!at_end() && peek() == '|') {
            ++pos_;
            branches.push_back(parse_cat(depth));
        }
        if (branches.size() == 1) return std::move(branches[0]);
        auto n = make(Node::Alt);
        n->kids = std::move(branches);
        return n;
    }

    NodePtr parse_cat(int depth) {
        auto n = make(Node::Cat);
        while (!at_end() && peek() != '|' && peek() != ')') n->kids.push_back(parse_repeat(depth));
        if (n->kids.empty()) return make(Node::Empty);
        if (n->kids.size() == 1) return std::move(n->kids[0]);
        return n;
    }

    bool read_braces(std::size_t at, int& lo, int& hi, std::size_t& end) const {
        std::size_t i = at + 1;
        auto number = [&](int& v) {
            if (i >= pat_.size() || pat_[i] < '0' || pat_[i] > '9') return false;
            long long acc = 0;
            while (i < pat_.size() && pat_[i] >= '0' && pat_[i] <= '9') {
                acc = acc * 10 + (pat_[i] - '0');
                if (acc > 100000) acc = 100000;
                ++i;
            }
            v = static_cast<int>(acc);
            return true;
        };
        if (!number(lo)) return false;
        hi = lo;
        if (i < pat_.size() && pat_[i] == ',') {
            ++i;
            if (i < pat_.size() && pat_[i] == '}') hi = -1;
            else if (!number(hi)) return false;
        }
        if (i >= pat_.size() || pat_[i] != '}') return false;
        end = i + 1;
        return true;
    }

    bool quantifier_ahead() const {
        if (at_end()) return false;
        const char c = peek();
        if (c == '*' || c == '+' || c == '?') return true;
        int lo = 0, hi = 0;
        std::size_t end = 0;
        return c == '{' && read_braces(pos_, lo, hi, end);
    }

    NodePtr parse_repeat(int depth) {
        const bool assertion = !at_end() && (peek() == '^' || peek() == '$' || (peek() == '\\' && pos_ + 1 < pat_.size() && (pat_[pos_ + 1] == 'b' || pat_[pos_ + 1] == 'B')));
        NodePtr atom = parse_atom(depth);
        if (!quantifier_ahead()) return atom;
        if (assertion) throw RegexError("a quantifier cannot follow ^, $ or a word boundary");
        int lo = 0, hi = 0;
        const char c = peek();
        if (c == '*') { lo = 0; hi = -1; ++pos_; }
        else if (c == '+') { lo = 1; hi = -1; ++pos_; }
        else if (c == '?') { lo = 0; hi = 1; ++pos_; }
        else {
            std::size_t end = 0;
            read_braces(pos_, lo, hi, end);
            pos_ = end;
            if (lo > kMaxRepeat || hi > kMaxRepeat) throw RegexError("a repeat count is larger than " + std::to_string(kMaxRepeat));
            if (hi != -1 && hi < lo) throw RegexError("a repeat range is out of order");
        }
        bool greedy = true;
        if (!at_end() && peek() == '?') {
            greedy = false;
            ++pos_;
        }
        if (quantifier_ahead()) throw RegexError("nothing to repeat: two quantifiers in a row");
        auto n = make(Node::Repeat);
        n->min = lo;
        n->max = hi;
        n->greedy = greedy;
        n->kids.push_back(std::move(atom));
        return n;
    }

    NodePtr literal(std::uint32_t cp) {
        auto n = make(Node::Char);
        n->cp = cp;
        return n;
    }

    NodePtr class_node(RangeList r) {
        auto n = make(Node::Class);
        n->cls = add_class(std::move(r));
        return n;
    }

    std::uint32_t read_hex(int digits) {
        std::uint32_t v = 0;
        for (int i = 0; i < digits; i++) {
            if (at_end()) throw RegexError("incomplete \\x or \\u escape");
            const char c = pat_[pos_++];
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else throw RegexError("incomplete \\x or \\u escape");
            v = v * 16 + static_cast<std::uint32_t>(d);
        }
        return v;
    }

    bool simple_escape(char c, std::uint32_t& cp) {
        switch (c) {
            case 'n': cp = '\n'; return true;
            case 't': cp = '\t'; return true;
            case 'r': cp = '\r'; return true;
            case 'f': cp = '\f'; return true;
            case 'v': cp = '\v'; return true;
            case '0':
                if (!at_end() && peek() >= '0' && peek() <= '9') throw RegexError("octal escapes are not supported");
                cp = 0;
                return true;
            case 'x': cp = read_hex(2); return true;
            case 'u': cp = read_hex(4); return true;
            default: return false;
        }
    }

    bool class_escape(char c, RangeList& set) {
        switch (c) {
            case 'd': set = digit_set(); return true;
            case 'D': set = complement(digit_set()); return true;
            case 'w': set = word_set(); return true;
            case 'W': set = complement(word_set()); return true;
            case 's': set = space_set(); return true;
            case 'S': set = complement(space_set()); return true;
            default: return false;
        }
    }

    NodePtr parse_atom(int depth) {
        if (at_end()) throw RegexError("unexpected end of the pattern");
        const char c = peek();
        if (c == '(') {
            ++pos_;
            bool capture = true;
            if (!at_end() && peek() == '?') {
                if (pos_ + 1 < pat_.size() && pat_[pos_ + 1] == ':') {
                    pos_ += 2;
                    capture = false;
                } else {
                    throw RegexError("lookahead, lookbehind and named groups are not supported; use (?: ) for a group that does not capture");
                }
            }
            int index = -1;
            if (capture) {
                if (groups_ >= kMaxGroups) throw RegexError("more than " + std::to_string(kMaxGroups) + " capture groups");
                index = ++groups_;
            }
            NodePtr inner = parse_alt(depth + 1);
            if (at_end() || peek() != ')') throw RegexError("missing ')'");
            ++pos_;
            auto n = make(Node::Group);
            n->group = index;
            n->kids.push_back(std::move(inner));
            return n;
        }
        if (c == '[') return parse_class();
        if (c == '.') { ++pos_; return make(Node::Any); }
        if (c == '^') { ++pos_; return make(Node::Bol); }
        if (c == '$') { ++pos_; return make(Node::Eol); }
        if (c == '*' || c == '+' || c == '?') throw RegexError(std::string("nothing to repeat before '") + c + "'");
        if (c == '{') {
            int lo = 0, hi = 0;
            std::size_t end = 0;
            if (read_braces(pos_, lo, hi, end)) throw RegexError("nothing to repeat before '{'");
            ++pos_;
            return literal('{');
        }
        if (c == '\\') {
            ++pos_;
            if (at_end()) throw RegexError("the pattern ends with a lone backslash");
            const char e = pat_[pos_];
            if (e == 'b') { ++pos_; return make(Node::WordB); }
            if (e == 'B') { ++pos_; return make(Node::NotWordB); }
            RangeList set;
            if (class_escape(e, set)) { ++pos_; return class_node(std::move(set)); }
            if (e >= '1' && e <= '9') throw RegexError("backreferences are not supported");
            std::uint32_t cp = 0;
            ++pos_;
            if (simple_escape(e, cp)) return literal(cp);
            if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z')) throw RegexError(std::string("the escape \\") + e + " is not supported");
            --pos_;
            return literal(next_cp());
        }
        return literal(next_cp());
    }

    NodePtr parse_class() {
        ++pos_;
        bool negate = false;
        if (!at_end() && peek() == '^') {
            negate = true;
            ++pos_;
        }
        RangeList ranges;
        while (true) {
            if (at_end()) throw RegexError("missing ']'");
            if (peek() == ']') {
                ++pos_;
                break;
            }
            RangeList set_lo;
            bool lo_is_set = false;
            std::uint32_t lo = class_atom(set_lo, lo_is_set);
            if (!at_end() && peek() == '-' && pos_ + 1 < pat_.size() && pat_[pos_ + 1] != ']') {
                const std::size_t save = pos_;
                ++pos_;
                RangeList set_hi;
                bool hi_is_set = false;
                std::uint32_t hi = class_atom(set_hi, hi_is_set);
                if (lo_is_set || hi_is_set) {
                    pos_ = save;
                } else {
                    if (hi < lo) throw RegexError("a character range is out of order");
                    ranges.emplace_back(lo, hi);
                    continue;
                }
            }
            if (lo_is_set) ranges.insert(ranges.end(), set_lo.begin(), set_lo.end());
            else ranges.emplace_back(lo, lo);
        }
        if (negate) ranges = complement(std::move(ranges));
        return class_node(std::move(ranges));
    }

    std::uint32_t class_atom(RangeList& set, bool& is_set) {
        if (peek() != '\\') return next_cp();
        ++pos_;
        if (at_end()) throw RegexError("the pattern ends with a lone backslash");
        const char e = pat_[pos_++];
        if (class_escape(e, set)) {
            is_set = true;
            return 0;
        }
        if (e == 'b') return 8;
        std::uint32_t cp = 0;
        if (simple_escape(e, cp)) return cp;
        if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') || (e >= '1' && e <= '9'))
            throw RegexError(std::string("the escape \\") + e + " is not supported inside [ ]");
        --pos_;
        return next_cp();
    }

    void emit(const Node& n) {
        switch (n.kind) {
            case Node::Empty: break;
            case Node::Char: push({Regex::Op::Char, static_cast<int>(n.cp), 0}); break;
            case Node::Any: push({Regex::Op::Any, 0, 0}); break;
            case Node::Class: push({Regex::Op::Class, n.cls, 0}); break;
            case Node::Bol: push({Regex::Op::Bol, 0, 0}); break;
            case Node::Eol: push({Regex::Op::Eol, 0, 0}); break;
            case Node::WordB: push({Regex::Op::WordB, 0, 0}); break;
            case Node::NotWordB: push({Regex::Op::NotWordB, 0, 0}); break;
            case Node::Cat:
                for (const auto& k : n.kids) emit(*k);
                break;
            case Node::Alt: {
                std::vector<int> jumps;
                for (std::size_t i = 0; i < n.kids.size(); i++) {
                    if (i + 1 < n.kids.size()) {
                        const int split = push({Regex::Op::Split, 0, 0});
                        out_.prog_[static_cast<std::size_t>(split)].x = static_cast<int>(out_.prog_.size());
                        emit(*n.kids[i]);
                        jumps.push_back(push({Regex::Op::Jmp, 0, 0}));
                        out_.prog_[static_cast<std::size_t>(split)].y = static_cast<int>(out_.prog_.size());
                    } else {
                        emit(*n.kids[i]);
                    }
                }
                for (int j : jumps) out_.prog_[static_cast<std::size_t>(j)].x = static_cast<int>(out_.prog_.size());
                break;
            }
            case Node::Group:
                if (n.group >= 0) push({Regex::Op::Save, 2 * n.group, 0});
                emit(*n.kids[0]);
                if (n.group >= 0) push({Regex::Op::Save, 2 * n.group + 1, 0});
                break;
            case Node::Repeat: emit_repeat(n); break;
        }
    }

    void set_split(int at, int body, int exit, bool greedy) {
        Regex::Inst& s = out_.prog_[static_cast<std::size_t>(at)];
        s.x = greedy ? body : exit;
        s.y = greedy ? exit : body;
    }

    void emit_repeat(const Node& n) {
        const Node& child = *n.kids[0];
        if (n.max == -1) {
            if (n.min == 0) {
                const int split = push({Regex::Op::Split, 0, 0});
                const int body = static_cast<int>(out_.prog_.size());
                emit(child);
                const int jump = push({Regex::Op::Jmp, split, 0});
                (void)jump;
                set_split(split, body, static_cast<int>(out_.prog_.size()), n.greedy);
            } else {
                for (int i = 0; i + 1 < n.min; i++) emit(child);
                const int body = static_cast<int>(out_.prog_.size());
                emit(child);
                const int split = push({Regex::Op::Split, 0, 0});
                set_split(split, body, static_cast<int>(out_.prog_.size()), n.greedy);
            }
            return;
        }
        for (int i = 0; i < n.min; i++) emit(child);
        std::vector<int> splits;
        for (int i = n.min; i < n.max; i++) {
            const int split = push({Regex::Op::Split, 0, 0});
            splits.push_back(split);
            const int body = static_cast<int>(out_.prog_.size());
            (n.greedy ? out_.prog_[static_cast<std::size_t>(split)].x : out_.prog_[static_cast<std::size_t>(split)].y) = body;
            emit(child);
        }
        const int end = static_cast<int>(out_.prog_.size());
        for (int s : splits) {
            Regex::Inst& in = out_.prog_[static_cast<std::size_t>(s)];
            (n.greedy ? in.y : in.x) = end;
        }
    }
};

bool Regex::CharClass::contains(std::uint32_t cp) const {
    std::size_t lo = 0;
    std::size_t hi = ranges.size();
    while (lo < hi) {
        const std::size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid].first) hi = mid;
        else if (cp > ranges[mid].second) lo = mid + 1;
        else return true;
    }
    return false;
}

std::shared_ptr<const Regex> Regex::compile(const std::string& pattern, std::string& error) {
    auto re = std::make_shared<Regex>();
    try {
        RegexCompiler c(pattern, *re);
        c.run();
    } catch (const RegexError& e) {
        error = e.what();
        return nullptr;
    }
    return re;
}

namespace {

struct ThreadList {
    std::vector<int> pcs;
    std::vector<int> caps;
    std::vector<std::uint32_t> mark;
    std::uint32_t gen = 0;

    void reset(std::size_t program_size) {
        pcs.clear();
        caps.clear();
        if (mark.size() != program_size) {
            mark.assign(program_size, 0);
            gen = 0;
        }
        if (++gen == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            gen = 1;
        }
    }
};

struct Frame {
    int pc;
    int slot;
    int old;
};

}

bool Regex::search(const std::string& text, std::size_t from, std::vector<int>& out, bool want_groups) const {
    const std::size_t n = text.size();
    const std::size_t ncaps = want_groups ? static_cast<std::size_t>(2 * (groups_ + 1)) : 2;
    const std::size_t psize = prog_.size();
    ThreadList clist;
    ThreadList nlist;
    clist.reset(psize);
    nlist.reset(psize);
    std::vector<int> work(ncaps, -1);
    std::vector<int> best(ncaps, -1);
    std::vector<Frame> stack;
    bool matched = false;

    auto word_at = [&](std::size_t pos, bool before) {
        if (before) {
            if (pos == 0) return false;
            return is_word_cp(static_cast<unsigned char>(text[pos - 1]));
        }
        if (pos >= n) return false;
        return is_word_cp(static_cast<unsigned char>(text[pos]));
    };

    auto add = [&](ThreadList& list, int start_pc, std::size_t pos) {
        stack.clear();
        stack.push_back({start_pc, -1, 0});
        while (!stack.empty()) {
            const Frame f = stack.back();
            stack.pop_back();
            if (f.slot >= 0) {
                work[static_cast<std::size_t>(f.slot)] = f.old;
                continue;
            }
            int pc = f.pc;
            while (true) {
                if (list.mark[static_cast<std::size_t>(pc)] == list.gen) break;
                list.mark[static_cast<std::size_t>(pc)] = list.gen;
                const Inst& in = prog_[static_cast<std::size_t>(pc)];
                bool consumed = false;
                switch (in.op) {
                    case Op::Jmp:
                        pc = in.x;
                        continue;
                    case Op::Split:
                        stack.push_back({in.y, -1, 0});
                        pc = in.x;
                        continue;
                    case Op::Save:
                        if (static_cast<std::size_t>(in.x) < ncaps) {
                            stack.push_back({0, in.x, work[static_cast<std::size_t>(in.x)]});
                            work[static_cast<std::size_t>(in.x)] = static_cast<int>(pos);
                        }
                        ++pc;
                        continue;
                    case Op::Bol:
                        if (pos != 0) break;
                        ++pc;
                        continue;
                    case Op::Eol:
                        if (pos != n) break;
                        ++pc;
                        continue;
                    case Op::WordB:
                        if (word_at(pos, true) == word_at(pos, false)) break;
                        ++pc;
                        continue;
                    case Op::NotWordB:
                        if (word_at(pos, true) != word_at(pos, false)) break;
                        ++pc;
                        continue;
                    default:
                        consumed = true;
                        break;
                }
                if (consumed) {
                    list.pcs.push_back(pc);
                    list.caps.insert(list.caps.end(), work.begin(), work.end());
                }
                break;
            }
        }
    };

    std::size_t pos = from;
    while (true) {
        if (!matched) {
            std::fill(work.begin(), work.end(), -1);
            work[0] = static_cast<int>(pos);
            add(clist, 0, pos);
        }
        if (clist.pcs.empty()) {
            if (matched || pos >= n || (anchored_start_ && pos > 0)) break;
            int len = 1;
            decode_at(text, pos, len);
            pos += static_cast<std::size_t>(len);
            clist.reset(psize);
            continue;
        }
        int len = 1;
        std::uint32_t cp = 0;
        const bool have = pos < n;
        if (have) cp = decode_at(text, pos, len);
        nlist.reset(psize);
        for (std::size_t k = 0; k < clist.pcs.size(); k++) {
            const int pc = clist.pcs[k];
            const Inst& in = prog_[static_cast<std::size_t>(pc)];
            const int* caps = clist.caps.data() + k * ncaps;
            if (in.op == Op::Match) {
                best.assign(caps, caps + ncaps);
                matched = true;
                break;
            }
            if (!have) continue;
            bool ok = false;
            if (in.op == Op::Char) ok = cp == static_cast<std::uint32_t>(in.x);
            else if (in.op == Op::Any) ok = cp != '\n' && cp != '\r' && cp != 0x2028 && cp != 0x2029;
            else if (in.op == Op::Class) ok = classes_[static_cast<std::size_t>(in.x)].contains(cp);
            if (ok) {
                work.assign(caps, caps + ncaps);
                add(nlist, pc + 1, pos + static_cast<std::size_t>(len));
            }
        }
        std::swap(clist, nlist);
        if (!have) break;
        pos += static_cast<std::size_t>(len);
    }
    if (matched) out = best;
    return matched;
}

}
