#pragma once

#include <utility>
#include <cstddef>
#include <functional>

namespace csy {

struct RcCycleNode {
    using Visit = std::function<void(RcCycleNode*)>;

    virtual ~RcCycleNode();
    virtual void visit_edges(const Visit& visit) const = 0;
    virtual void clear_edges() noexcept = 0;
    void suspect() noexcept;
    void forget() noexcept;

    int count = 1;
    RcCycleNode* next = nullptr;
    RcCycleNode** previous_link = nullptr;
};

void collect_value_cycles(bool force = false) noexcept;

template <typename T>
struct RcCycleTraits {
    static constexpr bool tracked = false;
};

template <typename T, bool = RcCycleTraits<T>::tracked>
struct RcStorage {
    T value;
    int count = 1;
    template <typename... Args>
    explicit RcStorage(Args&&... args) : value(std::forward<Args>(args)...) {}
};

template <typename T>
struct RcStorage<T, true> : RcCycleNode {
    T value;
    template <typename... Args>
    explicit RcStorage(Args&&... args) : value(std::forward<Args>(args)...) {}
    void visit_edges(const Visit& visit) const override { RcCycleTraits<T>::visit(value, visit); }
    void clear_edges() noexcept override { RcCycleTraits<T>::clear(value); }
};

template <typename T>
class Rc {
public:
    Rc() noexcept : ctrl_(nullptr) {}
    Rc(std::nullptr_t) noexcept : ctrl_(nullptr) {}

    Rc(const Rc& other) noexcept : ctrl_(other.ctrl_) {
        if (ctrl_) ++ctrl_->count;
    }
    Rc(Rc&& other) noexcept : ctrl_(other.ctrl_) {
        other.ctrl_ = nullptr;
    }

    Rc& operator=(const Rc& other) noexcept {
        if (this != &other) {
            release();
            ctrl_ = other.ctrl_;
            if (ctrl_) ++ctrl_->count;
        }
        return *this;
    }
    Rc& operator=(Rc&& other) noexcept {
        if (this != &other) {
            release();
            ctrl_ = other.ctrl_;
            other.ctrl_ = nullptr;
        }
        return *this;
    }
    Rc& operator=(std::nullptr_t) noexcept {
        release();
        return *this;
    }

    ~Rc() { release(); }

    T* get() const noexcept { return ctrl_ ? &ctrl_->value : nullptr; }
    T* operator->() const noexcept { return get(); }
    T& operator*() const noexcept { return *get(); }
    explicit operator bool() const noexcept { return ctrl_ != nullptr; }
    bool unique() const noexcept { return ctrl_ && ctrl_->count == 1; }
    size_t use_count() const noexcept { return ctrl_ ? static_cast<size_t>(ctrl_->count) : 0; }
    RcCycleNode* cycle_node() const noexcept {
        if constexpr (RcCycleTraits<T>::tracked) return ctrl_;
        return nullptr;
    }

    bool operator==(const Rc& other) const noexcept { return ctrl_ == other.ctrl_; }
    bool operator!=(const Rc& other) const noexcept { return ctrl_ != other.ctrl_; }
    bool operator==(std::nullptr_t) const noexcept { return ctrl_ == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return ctrl_ != nullptr; }

    template <typename... Args>
    static Rc<T> make(Args&&... args) {
        return Rc<T>(new Ctrl(std::forward<Args>(args)...));
    }

private:
    using Ctrl = RcStorage<T>;

    explicit Rc(Ctrl* c) noexcept : ctrl_(c) {}

    void release() noexcept {
        if (!ctrl_) return;
        if (--ctrl_->count == 0) delete ctrl_;
        else if constexpr (RcCycleTraits<T>::tracked) ctrl_->suspect();
        ctrl_ = nullptr;
    }

    Ctrl* ctrl_;
};

template <typename T, typename... Args>
Rc<T> make_rc(Args&&... args) {
    return Rc<T>::make(std::forward<Args>(args)...);
}

}

