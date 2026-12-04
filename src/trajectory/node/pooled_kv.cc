#include "trajectory/node/pooled_kv.h"

namespace sunlight::trajectory::node {

void PooledKv::SetPool(uint8_t* pool, uint32_t slots) {
  std::lock_guard<std::mutex> lock(mu_);
  pool_ = pool;
  slots_ = slots;
  blocks_.clear();
  free_.clear();
  for (uint32_t s = 0; s < slots; ++s) free_.insert(free_.end(), s);
}

bool PooledKv::EnsureLocked(BlockId block, uint32_t pages) {
  auto [it, fresh] = blocks_.try_emplace(block);
  Pages& p = it->second;
  if (p.slots.size() >= pages) return true;
  const size_t more = pages - p.slots.size();
  if (free_.size() < more) {  // all or nothing
    if (fresh) blocks_.erase(it);
    return false;
  }
  // Contiguous pages copy as one run (64 KB pages one by one are ~5x slower):
  // take the slot right after the block's last one when it is free, else the
  // lowest free slot (which starts the next run).
  for (size_t i = 0; i < more; ++i) {
    auto next = p.slots.empty() ? free_.end() : free_.find(p.slots.back() + 1);
    if (next == free_.end()) next = free_.begin();
    p.slots.push_back(*next);
    free_.erase(next);
  }
  return true;
}

bool PooledKv::Ensure(BlockId block, uint32_t pages) {
  std::lock_guard<std::mutex> lock(mu_);
  return EnsureLocked(block, pages);
}

uint32_t PooledKv::FreeSlots() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<uint32_t>(free_.size());
}

std::vector<uint32_t> PooledKv::SlotsOf(BlockId block) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = blocks_.find(block);
  return it == blocks_.end() ? std::vector<uint32_t>{} : it->second.slots;
}

uint8_t* PooledKv::Page(BlockId block, uint32_t layer, uint32_t page) {
  std::lock_guard<std::mutex> lock(mu_);
  if (pool_ == nullptr || !EnsureLocked(block, page + 1)) return nullptr;
  const uint32_t slot = blocks_.at(block).slots[page];
  return pool_ + (uint64_t{layer} * slots_ + slot) * page_bytes_;
}

void PooledKv::Release(TrajId block, uint32_t /*layer*/) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = blocks_.find(block);
  if (it == blocks_.end()) return;
  if (++it->second.released < layers_) return;  // other layers still use the slots
  free_.insert(it->second.slots.begin(), it->second.slots.end());
  blocks_.erase(it);
}

}  // namespace sunlight::trajectory::node
