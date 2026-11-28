#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace csy {

class Regex {
public:
    static std::shared_ptr<const Regex> compile(const std::string& pattern, std::string& error);

    int group_count() const { return groups_; }
    bool search(const std::string& text, std::size_t from, std::vector<int>& caps, bool want_groups) const;

    struct CharClass {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
        bool contains(std::uint32_t cp) const;
    };

    enum class Op : std::uint8_t { Char, Any, Class, Split, Jmp, Save, Bol, Eol, WordB, NotWordB, Match };

    struct Inst {
        Op op = Op::Match;
        int x = 0;
        int y = 0;
    };

private:
    friend class RegexCompiler;
    std::vector<Inst> prog_;
    std::vector<CharClass> classes_;
    int groups_ = 0;
    bool anchored_start_ = false;
};

}
