#include "trajectory/node/scheduler.h"

namespace sunlight::trajectory::node {

TurnScheduler::TurnScheduler(SchedulerConfig config, uint32_t gpus)
    : config_(config), role_(gpus, Role::kIdle), since_(gpus, 0), last_work_(gpus, 0) {}

bool TurnScheduler::Fits(const GpuLoad& l, const Ask& a, uint32_t gpu) const {
  const uint64_t there = gpu < a.resident.size() ? a.resident[gpu] : 0;
  const uint64_t missing = a.bytes > there ? a.bytes - there : 0;
  return l.attached && l.hbm_free >= missing;
}

void TurnScheduler::SetRole(uint32_t gpu, Role r, uint64_t now) {
  if (role_[gpu] == r) return;
  role_[gpu] = r;
  since_[gpu] = now;
  last_work_[gpu] = now;
}

uint32_t TurnScheduler::PlacePrefill(const std::vector<GpuLoad>& load, const Ask& ask, uint64_t now) {
  const uint32_t n = static_cast<uint32_t>(load.size());
  auto room = [&](uint32_t g) {  // an empty prefill GPU takes any size
    return load[g].prefill_tokens == 0 ||
           load[g].prefill_tokens + ask.prefill_tokens <= config_.prefill_budget;
  };
  auto home = [&](uint32_t g) { return ask.home_arena == Ask::kAnyArena || load[g].arena == ask.home_arena; };
  uint32_t pick = kNone;
  // 1-2. a prefill GPU with room: home socket first; least queued first.
  for (int pass = 0; pass < 2 && pick == kNone; ++pass) {
    for (uint32_t g = 0; g < n; ++g) {
      if (role_[g] != Role::kPrefill || !room(g) || !Fits(load[g], ask, g)) continue;
      if (pass == 0 && !home(g)) continue;
      if (pick == kNone || load[g].prefill_tokens < load[pick].prefill_tokens) pick = g;
    }
  }
  // 3. an idle GPU: home socket first.
  for (int pass = 0; pass < 2 && pick == kNone; ++pass) {
    for (uint32_t g = 0; g < n && pick == kNone; ++g) {
      if (role_[g] != Role::kIdle || !Fits(load[g], ask, g) || (pass == 0 && !home(g))) continue;
      pick = g;
      SetRole(g, Role::kPrefill, now);
    }
  }
  // 4. the decode GPU with the fewest decodes (its own role must be settled).
  if (pick == kNone) {
    for (uint32_t g = 0; g < n; ++g) {
      if (role_[g] != Role::kDecode || !CanChange(g, now) || !Fits(load[g], ask, g)) continue;
      if (pick == kNone || load[g].decodes < load[pick].decodes) pick = g;
    }
    if (pick != kNone) SetRole(pick, Role::kPrefill, now);
  }
  if (pick != kNone) last_work_[pick] = now;
  return pick;
}

uint32_t TurnScheduler::PlaceDecode(const std::vector<GpuLoad>& load, const Ask& ask, uint64_t now,
                                    uint32_t exclude) {
  const uint32_t n = static_cast<uint32_t>(load.size());
  auto usable = [&](uint32_t g) {
    return g != exclude && role_[g] == Role::kDecode && load[g].decodes < config_.decode_cap &&
           Fits(load[g], ask, g);
  };
  uint32_t pick = kNone;
  // the least loaded decode GPU with room: what "balanced" is measured against
  uint32_t fewest = UINT32_MAX;
  for (uint32_t g = 0; g < n; ++g) {
    if (usable(g) && load[g].decodes < fewest) fewest = load[g].decodes;
  }
  // 1. all of its KV is already in a decode GPU's HBM: zero copies -- unless
  //    (spreading) that GPU is more than rebalance_slack decodes above the
  //    least loaded one: then moving is cheaper than the imbalance.
  for (uint32_t g = 0; g < n && pick == kNone; ++g) {
    if (!usable(g) || ask.bytes == 0 || g >= ask.resident.size() || ask.resident[g] < ask.bytes) continue;
    if (config_.decode_spread && load[g].decodes > fewest + config_.rebalance_slack) continue;
    pick = g;
  }
  // 2-3. a decode GPU with room: home socket first; the fewest decodes
  //      (spread) or the most (pack).
  for (int pass = 0; pass < 2 && pick == kNone; ++pass) {
    for (uint32_t g = 0; g < n; ++g) {
      if (!usable(g)) continue;
      if (pass == 0 && ask.home_arena != Ask::kAnyArena && load[g].arena != ask.home_arena) continue;
      if (pick == kNone) {  // (load[pick] only once there is a pick)
        pick = g;
      } else if (config_.decode_spread ? load[g].decodes < load[pick].decodes
                                       : load[g].decodes > load[pick].decodes) {
        pick = g;
      }
    }
  }
  // 4. an idle GPU becomes decode: home socket first.
  for (int pass = 0; pass < 2 && pick == kNone; ++pass) {
    for (uint32_t g = 0; g < n && pick == kNone; ++g) {
      if (g == exclude || role_[g] != Role::kIdle || !Fits(load[g], ask, g)) continue;
      if (pass == 0 && ask.home_arena != Ask::kAnyArena && load[g].arena != ask.home_arena) continue;
      pick = g;
      SetRole(g, Role::kDecode, now);
    }
  }
  if (pick != kNone) last_work_[pick] = now;
  return pick;  // kNone: queue
}

void TurnScheduler::Tick(const std::vector<GpuLoad>& load, uint64_t now) {
  // is there a decode GPU with room? (then a prefill GPU stepping back has no
  // reason to start decoding: its sessions resume over there)
  bool decode_room = false;
  for (uint32_t g = 0; g < role_.size(); ++g) {
    if (role_[g] == Role::kDecode && load[g].attached && load[g].decodes < config_.decode_cap) decode_room = true;
  }
  for (uint32_t g = 0; g < role_.size(); ++g) {
    const GpuLoad& l = load[g];
    if (!l.attached) {  // nobody serves it: no role
      SetRole(g, Role::kIdle, now);
      continue;
    }
    const bool busy = role_[g] == Role::kPrefill ? l.prefill_tokens > 0 : l.decodes > 0;
    if (busy) {
      last_work_[g] = now;
      continue;
    }
    if (role_[g] == Role::kIdle || !CanChange(g, now) || now < last_work_[g] + config_.idle_ms) continue;
    if (role_[g] == Role::kPrefill) {
      // back to decoding only if it has decodes and nowhere else can take them
      SetRole(g, l.decodes > 0 && !decode_room ? Role::kDecode : Role::kIdle, now);
    } else {
      SetRole(g, Role::kIdle, now);
    }
  }
}

}  // namespace sunlight::trajectory::node
