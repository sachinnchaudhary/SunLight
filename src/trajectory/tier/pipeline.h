#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "trajectory/tier/mover.h"

namespace sunlight::trajectory {
    class Pipeline {
     public:
     struct Done {
        Action action;
        bool ok = false;
     };
     Pipeline(Mover* down, Mover* up);
     ~Pipeline();
     Pipeline(const Pipeline&) = delete;
     Pipeline& operator=(const Pipeline&) = delete;

     void Submit(const std::vector<Action>& actions);
     std::vector<Done> Poll(bool wait = false);
     size_t inflight() const;

     private:
     struct Lane {
        Mover* mover = nullptr;
        std::deque<Action> queue;
        std::thread thread;
     };

     void Loop(Lane* lane);

     mutable std::mutex mu_;
     std::condition_variable work_cv_, done_cv_;
     Lane down_, up_;
     std::vector<Done> done_;
     size_t inflight_ = 0;
     bool stop_ = false;
    };
}

