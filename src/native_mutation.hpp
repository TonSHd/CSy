#pragma once

#include "value.hpp"

#include <algorithm>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace csy {

struct NativeDictState {
    std::deque<Value> owners;
    std::unordered_map<const DictMap*, const Value*> borrowed;
    std::unordered_set<DictMap*> local;
    std::unordered_map<DictMap*, DictMap> snapshots;
    std::unordered_map<DictMap*, std::unordered_map<std::string, Value>> replaced;
    size_t bytes = 0;

    bool charge(size_t size) {
        constexpr size_t limit = 64 * 1024 * 1024;
        if (size > limit - bytes) return false;
        bytes += size;
        return true;
    }

    bool write(DictMap& dict, const std::string& key, Value value) {
        const bool journal = !local.count(&dict) && !snapshots.count(&dict);
        auto item = dict.find(key);
        if (item != dict.end()) {
            if (journal) {
                auto& originals = replaced[&dict];
                if (!originals.count(key)) {
                    if (!charge(sizeof(DictMap::value_type) + key.size())) return false;
                    originals.emplace(key, item->second);
                }
            }
            item->second = std::move(value);
            return true;
        }
        if (journal) {
            // An insertion can reorder or grow the map. Reconstruct the
            // original snapshot before inserting so rollback only moves it.
            if (dict.size() > 65536) return false;
            for (const auto& entry : dict)
                if (!charge(sizeof(DictMap::value_type)) || !charge(entry.first.size())) return false;
            DictMap original = dict;
            auto prior = replaced.find(&dict);
            if (prior != replaced.end()) {
                for (const auto& [name, old] : prior->second) original.find(name)->second = old;
            }
            snapshots.emplace(&dict, std::move(original));
            if (prior != replaced.end()) {
                for (const auto& [name, old] : prior->second) bytes -= sizeof(DictMap::value_type) + name.size();
                replaced.erase(prior);
            }
        }
        if (!charge(sizeof(DictMap::value_type)) || !charge(key.size())) return false;
        dict.emplace(key, std::move(value));
        return true;
    }

    bool has_writes() const { return !replaced.empty() || !snapshots.empty(); }

    void rollback() {
        for (auto& [dict, original] : snapshots) *dict = std::move(original);
        snapshots.clear();
        for (auto& [dict, originals] : replaced)
            for (auto& [key, original] : originals) dict->find(key)->second = std::move(original);
        replaced.clear();
    }
};

class NativeVectorJournal {
public:
    void record_append(std::vector<Value>& vector) {
        original_sizes.try_emplace(&vector, vector.size());
    }

    bool has_appends() const { return !original_sizes.empty(); }

    void record_write(std::vector<Value>& vector, size_t index, const Value& previous) {
        const auto size = original_sizes.find(&vector);
        const size_t original_size = size == original_sizes.end() ? vector.size() : size->second;
        // Appended elements disappear on rollback. Dense writes use
        // one snapshot instead of allocating a map node per element.
        if (index >= original_size || dense_originals.count(&vector)) return;
        auto& entries = original_values[&vector];
        if (entries.size() >= std::max<size_t>(64, original_size / 8)) {
            std::vector<Value> snapshot(vector.begin(), vector.begin() + original_size);
            for (const auto& [old_index, original] : entries)
                if (old_index < snapshot.size()) snapshot[old_index] = original;
            dense_originals.emplace(&vector, std::move(snapshot));
            entries.clear();
        } else entries.try_emplace(index, previous);
    }

    void rollback() {
        for (auto& [vector, entries] : original_values)
            for (auto& [index, original] : entries) (*vector)[index] = std::move(original);
        original_values.clear();
        for (auto& [vector, originals] : dense_originals)
            for (size_t i = 0; i < originals.size(); ++i) (*vector)[i] = std::move(originals[i]);
        dense_originals.clear();
        for (auto& [vector, size] : original_sizes) vector->resize(size);
        original_sizes.clear();
    }

private:
    std::unordered_map<std::vector<Value>*, std::unordered_map<size_t, Value>> original_values;
    std::unordered_map<std::vector<Value>*, std::vector<Value>> dense_originals;
    std::unordered_map<std::vector<Value>*, size_t> original_sizes;
};

} // namespace csy
