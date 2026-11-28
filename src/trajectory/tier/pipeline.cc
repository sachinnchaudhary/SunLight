#include "trajectory/tier/pipeline.h" 
#include <utility>

namespace sunlight::trajectory {  
    Pipeline::Pipeline(Mover* down, Mover* up) {  
        down_.mover = down;  
        up_.mover = up; 
        down_.thread = std::thread(&Pipeline::Loop, this, &down_);  
        up_.thread = std::thread(&Pipeline::Loop, this, &up_);
    }
Pipeline::~Pipeline() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  work_cv_.notify_all();
  down_.thread.join();
  up_.thread.join();
}

void Pipeline::Submit(const std::vector<Action>& actions) {
  // Frees first, outside the lock: they only touch tiers, which lock themselves.
  for (const Action& a : actions) {
    if (a.kind == ActionKind::kFree) (void)down_.mover->Run(a);
  }
  bool any = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const Action& a : actions) {
      if (a.kind != ActionKind::kCopy) continue;
      (a.to == Tier::kHbm ? up_ : down_).queue.push_back(a);
      ++inflight_;
      any = true;
    }
  }
  if (any) work_cv_.notify_all();
}
void Pipeline::Loop(Lane* lane) {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    work_cv_.wait(lock, [&] { return stop_ || !lane->queue.empty(); });
    if (stop_) return;
    const Action a = lane->queue.front();
    lane->queue.pop_front();
    lock.unlock();
    const bool ok = lane->mover->Run(a).ok();  // the copy itself: no lock held
    lock.lock();
    done_.push_back({a, ok});
    --inflight_;
    done_cv_.notify_all();
  }
}
std::vector<Pipeline::Done> Pipeline::Poll(bool wait) {
  std::unique_lock<std::mutex> lock(mu_);
  if (wait) done_cv_.wait(lock, [&] { return !done_.empty() || inflight_ == 0; });
  return std::exchange(done_, {});
}

size_t Pipeline::inflight() const {
  std::lock_guard<std::mutex> lock(mu_);
  return inflight_;
}

}