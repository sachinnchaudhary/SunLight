#include "trajectory/core/policy.h"

#include <algorithm>
#include <chrono>

namespace sunlight::trajectory {

Policy::Policy(PolicyConfig config) : config_(std::move(config)) {
  if (config_.gpu_arena.empty()) config_.gpu_arena = {0};
  arenas_ = *std::max_element(config_.gpu_arena.begin(), config_.gpu_arena.end()) + 1;
  stats_.hbm_used.assign(gpus(), 0);
  gpu_version_.assign(gpus(), 0);
  stats_.host_used.assign(arenas_, 0);
  pending_demote_bytes_.assign(arenas_, 0);
}

Policy::Block* Policy::FindBlock(BlockId id) {
  auto it = blocks_.find(id);
  return it == blocks_.end() ? nullptr : &it->second;
}

const Policy::Block* Policy::FindBlock(BlockId id) const {
  auto it = blocks_.find(id);
  return it == blocks_.end() ? nullptr : &it->second;
}

Policy::Session* Policy::FindSession(TrajId id) {
  auto it = sessions_.find(id);
  return it == sessions_.end() ? nullptr : &it->second;
}

const Policy::Session* Policy::FindSession(TrajId id) const {
  auto it = sessions_.find(id);
  return it == sessions_.end() ? nullptr : &it->second;
}

bool Policy::Parked(const Block& b) {
  return std::all_of(b.active.begin(), b.active.end(), [](uint32_t n) { return n == 0; });
}

bool Policy::OnAnyGpu(const Layer& l) {
  return std::any_of(l.gpu.begin(), l.gpu.end(), [](const OnGpu& g) { return g.hbm; });
}

bool Policy::Restoring(const Layer& l) {
  return std::any_of(l.gpu.begin(), l.gpu.end(), [](const OnGpu& g) { return g.restoring; });
}

// May this layer leave gpu's HBM? Only if nothing is copying it there or out
// of it, and its bytes survive somewhere else: below HBM or on another GPU.
std::string Policy::Describe(uint32_t gpu) const {
  uint64_t blocks = 0, active = 0, parked_here = 0, clean = 0, busy = 0, droppable = 0, pages_here = 0, lost = 0;
  for (const auto& [id, b] : blocks_) {
    ++blocks;
    bool here = false, is_clean = true, is_busy = false, is_lost = false;
    for (const Layer& l : b.layers) {
      is_lost = is_lost || l.lost;
      const OnGpu& o = l.gpu[gpu];
      if (!o.hbm) continue;
      here = true;
      is_clean = is_clean && Clean(b, l, gpu);
      is_busy = is_busy || o.restoring || o.reading > 0 || (l.copying_down && l.write_gpu == gpu);
    }
    lost += is_lost;
    if (here) pages_here += Pages(b);
    if (b.active[gpu] > 0) {
      ++active;
    } else if (here) {
      ++parked_here;
      clean += is_clean;
      busy += is_busy;
      droppable += !is_busy && Alive(b) && Parked(b);
    }
  }
  const uint64_t gib = 1ull << 30;
  std::string out = "policy: blocks=" + std::to_string(blocks) + " active=" + std::to_string(active) +
                    " parked_in_hbm=" + std::to_string(parked_here) + " (clean=" + std::to_string(clean) +
                    " busy=" + std::to_string(busy) + " droppable=" + std::to_string(droppable) + ")" +
                    " pages_in_hbm=" + std::to_string(pages_here) + " lost=" + std::to_string(lost) +
                    " hbm_used=" + std::to_string(stats_.hbm_used[gpu] / gib) + "/" +
                    std::to_string(config_.hbm_budget / gib) + "GiB";
  for (uint32_t a = 0; a < arenas_; ++a) {
    out += " host[" + std::to_string(a) + "]=" + std::to_string(stats_.host_used[a] / gib) + "/" +
           std::to_string(config_.host_budget / gib) + "GiB";
  }
  out += " copies_down=" + std::to_string(stats_.copies_down) + " hbm_freed=" +
         std::to_string(stats_.hbm_freed / gib) + "GiB skipped_unclean=" + std::to_string(stats_.skipped_unclean) +
         " lost_drops=" + std::to_string(stats_.lost_drops);
  return out;
}

std::string Policy::StatsJson() const {
  // Counters only (no walk over the blocks): safe to read while the daemon runs.
  const Stats& s = stats_;
  auto kv = [](const char* k, uint64_t v) { return std::string("\"") + k + "\": " + std::to_string(v); };
  std::string out = "{" + kv("copies_down", s.copies_down) + ", " + kv("copies_up", s.copies_up) + ", " +
                    kv("copies_peer", s.copies_peer) + ", " + kv("demotions", s.demotions) + ", " +
                    kv("hbm_freed_bytes", s.hbm_freed) + ", " + kv("skipped_unclean", s.skipped_unclean) + ", " +
                    kv("dup_drops", s.dup_drops) + ", " + kv("stale_drops", s.stale_drops) + ", " +
                    kv("lost_drops", s.lost_drops) + ", " + kv("resumes_hbm", s.resumes_hbm) + ", " +
                    kv("resumes_restore", s.resumes_restore) + ", " + kv("resumes_queued", s.resumes_queued) + ", " +
                    kv("resumes_lost", s.resumes_lost) + ", " + kv("recomputes", s.recomputes) + ", " +
                    kv("recompute_tokens", s.recompute_tokens) + ", " + kv("disk_used_bytes", s.disk_used);
  out += ", \"hbm_used_bytes\": [";
  for (size_t g = 0; g < s.hbm_used.size(); ++g) out += (g ? ", " : "") + std::to_string(s.hbm_used[g]);
  out += "], \"host_used_bytes\": [";
  for (size_t a = 0; a < s.host_used.size(); ++a) out += (a ? ", " : "") + std::to_string(s.host_used[a]);
  return out + "]}";
}

bool Policy::Clean(const Block& b, const Layer& l, uint32_t gpu) const {
  const OnGpu& here = l.gpu[gpu];
  if (!here.hbm || here.restoring || here.reading > 0 || (l.copying_down && l.write_gpu == gpu)) return false;
  const uint32_t pages = Pages(b);
  if (l.host_pages >= pages || l.disk_pages >= pages) return true;
  for (uint32_t g = 0; g < l.gpu.size(); ++g) {
    if (g != gpu && l.gpu[g].hbm) return true;
  }
  return false;
}

// A GPU holding this layer that no session uses the block on (so nothing
// writes it there): a safe write-through source. kAnyGpu if none.
uint32_t Policy::IdleSource(const Block& b, const Layer& l) const {
  for (uint32_t g = 0; g < l.gpu.size(); ++g) {
    if (l.gpu[g].hbm && !l.gpu[g].restoring && b.active[g] == 0) return g;
  }
  return kAnyGpu;
}

// A sealed block never changes; an own block changes only on the GPU its
// session is leased to -- and a session resuming elsewhere is leased nowhere.
uint32_t Policy::PeerSource(const Block& b, const Layer& l, uint32_t dst) const {
  for (uint32_t g = 0; g < l.gpu.size(); ++g) {
    if (g == dst || !l.gpu[g].hbm || l.gpu[g].restoring) continue;
    if (b.sealed || b.active[g] == 0) return g;
  }
  return kAnyGpu;
}

bool Policy::AllInHbm(const Session& s, uint32_t gpu) const {
  for (BlockId id : s.blocks) {
    for (const Layer& l : blocks_.at(id).layers) {
      if (!l.gpu[gpu].hbm) return false;
    }
  }
  return true;
}

Policy::Block Policy::NewBlock(BlockId id, uint64_t tokens, uint32_t arena) const {
  Block b;
  b.id = id;
  b.tokens = tokens;
  b.arena = arena;
  b.version = version_;
  b.active.assign(gpus(), 0);
  b.layers.resize(config_.layout.num_layers);
  for (Layer& l : b.layers) l.gpu.resize(gpus());
  return b;
}

void Policy::Free(Block& b, uint32_t layer, Tier tier, uint32_t gpu) {
  Layer& l = b.layers[layer];
  const uint64_t pb = config_.layout.PageBytes();
  uint32_t pages = 0;
  switch (tier) {
    case Tier::kHbm:
      pages = Pages(b);
      l.gpu[gpu].hbm = false;
      stats_.hbm_used[gpu] -= LayerBytes(b);
      break;
    case Tier::kHost:
      pages = l.host_reserved;
      stats_.host_used[b.arena] -= uint64_t{l.host_reserved} * pb;
      l.host_reserved = l.host_pages = 0;
      break;
    case Tier::kDisk:
      pages = l.disk_held;
      stats_.disk_used -= uint64_t{l.disk_held} * pb;
      l.disk_held = l.disk_pages = 0;
      break;
  }
  frees_.push_back({ActionKind::kFree, {b.id, layer, 0, pages}, tier, tier, gpu, b.arena});
}

void Policy::DropReservation(Block& b, Layer& l, uint32_t gpu) {
  if (!l.gpu[gpu].reserved) return;
  l.gpu[gpu].reserved = false;
  stats_.hbm_used[gpu] -= LayerBytes(b);
}

void Policy::QueueWrites(Block& b) {
  const uint32_t pages = Pages(b);
  for (uint32_t i = 0; i < b.layers.size(); ++i) {
    const Layer& l = b.layers[i];
    if (OnAnyGpu(l) && !l.copying_down && l.host_pages < pages) {
      write_q_.insert({b.park_seq, -static_cast<int64_t>(i), b.id});
    }
  }
}

// Its queued write-throughs go first (park_seq 0): HBM is waiting on them.
void Policy::Expedite(Block& b) {
  const BlockId id = b.id;
  std::vector<WriteKey> mine;
  for (const WriteKey& k : write_q_) {
    if (std::get<2>(k) == id && std::get<0>(k) != 0) mine.push_back(k);
  }
  for (const WriteKey& k : mine) {
    write_q_.erase(k);
    write_q_.insert({0, std::get<1>(k), id});
  }
  if (mine.empty()) QueueWrites(b);  // not queued at all (e.g. dropped from the queue): queue it
}

void Policy::DropDemotes(BlockId id) {
  for (auto it = demote_q_.begin(); it != demote_q_.end();) {
    if (std::get<3>(*it) != id) {
      ++it;
      continue;
    }
    const Block& b = blocks_.at(id);
    uint64_t& pending = pending_demote_bytes_[b.arena];
    pending -= std::min(pending, LayerBytes(b));
    it = demote_q_.erase(it);
  }
}

void Policy::CancelRestores(Block& b) {
  const BlockId id = b.id;
  std::erase_if(restore_q_, [id](const RestoreKey& k) { return std::get<3>(k) == id; });
  for (Layer& l : b.layers) {
    for (uint32_t g = 0; g < gpus(); ++g) {
      if (!l.gpu[g].restoring) DropReservation(b, l, g);
    }
  }
}

void Policy::Park(Block& b) {
  b.park_seq = ++seq_;
  CancelRestores(b);
  if (Stale(b)) {
    DropStale(b);  // never written through: it can't be used again
    return;
  }
  QueueWrites(b);
}

// Give up the session's GPU lease: its blocks are no longer in use there.
void Policy::Release(Session& s) {
  const uint32_t g = s.gpu;
  s.gpu = kAnyGpu;
  for (BlockId bid : s.blocks) {
    Block& b = blocks_.at(bid);
    --b.active[g];
    if (Parked(b)) Park(b);  // nobody anywhere uses it now
  }
}

std::vector<TrajId> Policy::SetWeightVersion(uint64_t v, uint32_t gpu) {
  std::vector<BlockId> crossed;  // fresh before, stale now
  for (auto& [id, b] : blocks_) {
    if (Alive(b) && !Stale(b)) crossed.push_back(id);
  }
  if (gpu == kAnyGpu) {
    gpu_version_.assign(gpus(), v);
  } else if (gpu < gpus()) {
    gpu_version_[gpu] = v;
  }
  // Staleness steps only once every GPU has the new weights: a session on a
  // GPU still uploading would recompute with the old ones, still stale.
  version_ = *std::min_element(gpu_version_.begin(), gpu_version_.end());
  std::erase_if(crossed, [&](BlockId id) { return !Stale(blocks_.at(id)); });

  std::vector<TrajId> stale;
  for (BlockId bid : crossed) {
    Block& b = blocks_.at(bid);
    if (Parked(b)) {
      DropStale(b);  // nobody reads it: free every copy now
    } else {
      CancelRestores(b);  // in use: HBM stays until the session is stopped
    }
    for (TrajId u : b.users) {
      Session& s = sessions_.at(u);
      if (IsHolder(u)) continue;  // internal: its members are reported instead
      if (std::find(stale.begin(), stale.end(), u) != stale.end()) continue;
      stale.push_back(u);
      if (s.queued) {  // was waiting to come back: its KV is gone
        s.queued = false;
        std::erase(wait_q_, u);
      }
      // A session in the middle of a turn (active) finishes it on the KV it
      // has: its tokens carry the version that sampled them, and the trainer's
      // staleness mask and importance ratio deal with the lag (async RL). Its
      // KV's staleness is applied when it pauses (Pause). One whose turn has
      // not started yet (restoring) stops now and is recomputed.
      if (s.state == TrajState::kRestoring) {
        s.state = TrajState::kStale;  // Append refused; its lease is kept
      }
    }
  }
  return stale;
}

void Policy::DropGpu(uint32_t g) {
  std::erase_if(restore_q_, [g](const RestoreKey& k) { return std::get<4>(k) == g; });
  std::erase_if(wait_q_, [&](TrajId t) {
    Session& s = sessions_.at(t);
    if (s.want_gpu != g) return false;
    s.queued = false;  // was waiting for that GPU: back to plain parked
    return true;
  });
  for (auto& [id, s] : sessions_) {
    if (s.gpu != g) continue;
    for (BlockId bid : s.blocks) --blocks_.at(bid).active[g];
    s.gpu = kAnyGpu;
    s.state = TrajState::kParked;  // back in the pool
  }
  for (auto& [id, b] : blocks_) {
    const uint32_t pages = Pages(b);
    for (Layer& l : b.layers) {
      OnGpu& here = l.gpu[g];
      if (here.hbm) stats_.hbm_used[g] -= LayerBytes(b);
      if (here.reserved) stats_.hbm_used[g] -= LayerBytes(b);
      here = OnGpu{};
      if (!OnAnyGpu(l) && l.host_pages < pages && l.disk_pages < pages) l.lost = true;
    }
    if (Alive(b) && Parked(b) && Stale(b)) DropStale(b);
  }
}

void Policy::DropStale(Block& b) {
  const BlockId id = b.id;
  std::erase_if(write_q_, [id](const WriteKey& k) { return std::get<2>(k) == id; });
  DropDemotes(id);
  bool dropped = false;
  for (uint32_t i = 0; i < b.layers.size(); ++i) {
    Layer& l = b.layers[i];
    l.lost = true;
    for (uint32_t g = 0; g < gpus(); ++g) {
      if (l.gpu[g].hbm && l.gpu[g].reading == 0 && !(l.copying_down && l.write_gpu == g)) {
        Free(b, i, Tier::kHbm, g);
        dropped = true;
      }
    }
    if (l.host_reserved > 0 && !l.copying_down && !l.demoting && !Restoring(l)) {
      Free(b, i, Tier::kHost);
      dropped = true;
    }
    if (l.disk_held > 0 && !l.demoting) {
      Free(b, i, Tier::kDisk);
      dropped = true;
    }
  }
  if (dropped) ++stats_.stale_drops;
}

// ---- session events ---------------------------------------------------------------------

Status Policy::Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix, uint32_t gpu) {
  if (gpu >= gpus()) return Status::InvalidArgument("no such GPU");
  if (sessions_.count(id) != 0 || blocks_.count(id) != 0) {
    return Status::AlreadyExists("trajectory exists");
  }
  uint64_t prefix_tokens = 0;
  for (BlockId p : prefix) {
    const Block* b = FindBlock(p);
    if (b == nullptr || !b->sealed) return Status::NotFound("no such shared prefix");
    if (Stale(*b)) return Status::InvalidArgument("stale prefix: the weights moved on");
    prefix_tokens += b->tokens;
  }
  if (tokens < prefix_tokens) return Status::InvalidArgument("tokens shorter than the prefix");

  const uint32_t arena = config_.gpu_arena[gpu];
  Block own = NewBlock(id, tokens - prefix_tokens, arena);
  own.version = gpu_version_[gpu];  // the weights of the GPU that computes it
  own.users = {id};
  for (Layer& l : own.layers) l.gpu[gpu].hbm = true;  // the model writes it there
  stats_.hbm_used[gpu] += config_.layout.Bytes(own.tokens);
  blocks_.emplace(id, std::move(own));
  for (BlockId p : prefix) blocks_.at(p).users.push_back(id);

  Session s;
  s.id = id;
  s.home_arena = arena;
  s.blocks = prefix;
  s.blocks.push_back(id);
  s.prefix_tokens = prefix_tokens;
  Session& ref = sessions_.emplace(id, std::move(s)).first->second;

  Status st = Activate(ref, gpu);
  if (!st.ok()) {  // undo: nothing was copied yet
    for (BlockId p : prefix) std::erase(blocks_.at(p).users, id);
    stats_.hbm_used[gpu] -= config_.layout.Bytes(tokens - prefix_tokens);
    blocks_.erase(id);
    sessions_.erase(id);
  }
  return st;
}

Status Policy::Append(TrajId id, uint64_t tokens) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  if (s->state == TrajState::kStale) {
    return Status::InvalidArgument("stale: KV older than max_staleness; Recompute or Finish");
  }
  if (s->state != TrajState::kActive) return Status::InvalidArgument("append needs an active trajectory");
  Block& b = blocks_.at(id);
  if (b.sealed) return Status::InvalidArgument("sealed: its KV is shared");
  const uint64_t before = s->prefix_tokens + b.tokens;
  if (tokens < before) return Status::InvalidArgument("KV is append-only");
  const uint64_t live = gpu_version_[s->gpu];  // the weights producing these tokens
  if (tokens > before && (s->spans.empty() || s->spans.back().version != live)) {
    s->spans.push_back({before, live});  // first token under these weights
  }
  if (tokens > before) b.version = std::min(b.version, live);  // its oldest KV
  const uint32_t old_pages = Pages(b);
  const uint32_t valid = (b.tokens % config_.layout.page_tokens == 0) ? old_pages : old_pages - 1;
  for (uint32_t i = 0; i < b.layers.size(); ++i) {
    Layer& l = b.layers[i];
    l.host_pages = std::min(l.host_pages, valid);
    l.disk_pages = std::min(l.disk_pages, valid);
    l.copy_limit = std::min(l.copy_limit, valid);
    // A copy left in another GPU's HBM no longer matches: only the leased GPU writes.
    for (uint32_t g = 0; g < gpus(); ++g) {
      if (g != s->gpu && l.gpu[g].hbm && l.gpu[g].reading == 0 && tokens > before) Free(b, i, Tier::kHbm, g);
    }
  }
  b.tokens = tokens - s->prefix_tokens;
  stats_.hbm_used[s->gpu] += uint64_t{Pages(b) - old_pages} * config_.layout.PageBytes() *
                             config_.layout.num_layers;
  return Status::OK();
}

Status Policy::RecordTokens(TrajId id, const std::vector<int32_t>& ids) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  s->token_ids.insert(s->token_ids.end(), ids.begin(), ids.end());
  return Status::OK();
}

Status Policy::OpenGroup(TrajId prompt, uint64_t prompt_tokens, const std::vector<TrajId>& members,
                         uint32_t gpu) {
  if (groups_.count(prompt) != 0) return Status::AlreadyExists("group exists");
  const uint64_t shared = prompt_tokens / config_.layout.page_tokens * config_.layout.page_tokens;
  const std::vector<BlockId> prefix = shared > 0 ? std::vector<BlockId>{prompt} : std::vector<BlockId>{};
  if (shared > 0) {
    Status s = Open(prompt, shared, {}, gpu);
    if (!s.ok()) return s;
    (void)Seal(prompt);  // whole pages by construction
  }
  for (size_t i = 0; i < members.size(); ++i) {
    Status s = Open(members[i], prompt_tokens, prefix, gpu);
    if (!s.ok()) {  // undo: nothing of the group stays
      for (size_t j = 0; j < i; ++j) (void)Finish(members[j]);
      if (shared > 0) (void)Finish(prompt);
      return s;
    }
  }
  if (shared > 0) (void)Pause(prompt);  // the holder never decodes
  groups_[prompt] = {shared > 0, members.size()};
  for (TrajId m : members) group_of_[m] = prompt;
  return Status::OK();
}

size_t Policy::GroupRunning(TrajId prompt) const {
  auto it = groups_.find(prompt);
  return it == groups_.end() ? 0 : it->second.running;
}

Status Policy::Seal(TrajId id) {
  Block& b = blocks_.at(id);
  if (b.tokens % config_.layout.page_tokens != 0) {
    return Status::InvalidArgument("seal needs whole pages");
  }
  b.sealed = true;
  return Status::OK();
}

Status Policy::Pause(TrajId id) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  if (s->state != TrajState::kActive) return Status::InvalidArgument("pause needs an active trajectory");
  s->state = TrajState::kParked;
  Release(*s);
  // KV that crossed max_staleness while its turn ran (SetWeightVersion lets an
  // active turn finish): dropped now that nobody reads it; the next resume
  // finds it lost and recomputes it under the current weights. A block other
  // sessions still use (a group's prompt) waits for the last of them.
  for (BlockId bid : s->blocks) {
    Block& b = blocks_.at(bid);
    b.expedited_ns = 0;  // a new park: any wait on its host copy starts over
    if (Stale(b) && Parked(b)) DropStale(b);
  }
  return Status::OK();
}

// No GPU named: where most of its KV already is (zero copies), else the
// first GPU of its home socket.
uint32_t Policy::PickGpu(const Session& s) const {
  uint32_t best = kAnyGpu;
  uint64_t most = 0;
  for (uint32_t g = 0; g < gpus(); ++g) {
    const uint64_t n = LayersInHbm(s.id, g);
    if (n > most) {
      most = n;
      best = g;
    }
  }
  if (best != kAnyGpu) return best;
  for (uint32_t g = 0; g < gpus(); ++g) {
    if (config_.gpu_arena[g] == s.home_arena) return g;
  }
  return 0;
}

Status Policy::Resume(TrajId id, uint32_t gpu) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  if (s->state != TrajState::kParked) return Status::InvalidArgument("resume needs a parked trajectory");
  if (gpu == kAnyGpu) gpu = s->queued ? s->want_gpu : PickGpu(*s);
  if (gpu >= gpus()) return Status::InvalidArgument("no such GPU");
  const bool nobody_ahead = std::none_of(wait_q_.begin(), wait_q_.end(), [&](TrajId q) {
    return sessions_.at(q).want_gpu == gpu;
  });
  if (!s->queued && nobody_ahead) {
    const bool here = AllInHbm(*s, gpu);
    Status st = Activate(*s, gpu);
    if (st.ok()) ++(here ? stats_.resumes_hbm : stats_.resumes_restore);
    if (st.code() != StatusCode::kBusy) return st;
  }
  if (!s->queued) {
    ++stats_.resumes_queued;
    s->queued = true;
    s->want_gpu = gpu;
    wait_q_.push_back(id);
  }
  return Status::Busy("queued: admitted oldest KV version first, then arrival order, as HBM frees");
}

uint64_t Policy::KvVersion(const Session& s) const {
  uint64_t v = UINT64_MAX;
  for (BlockId b : s.blocks) v = std::min(v, blocks_.at(b).version);
  return v;
}

// Per GPU: the oldest KV is closest to max_staleness, so it comes back first
// and finishes before crossing it; equal versions keep arrival order. A GPU
// whose head does not fit admits nobody else (no overtaking), but never holds
// up another GPU's queue.
void Policy::AdmitWaiting() {
  for (uint32_t g = 0; g < gpus(); ++g) {
    for (;;) {
      auto head = wait_q_.end();
      for (auto it = wait_q_.begin(); it != wait_q_.end(); ++it) {
        if (sessions_.at(*it).want_gpu != g) continue;
        if (head == wait_q_.end() || KvVersion(sessions_.at(*it)) < KvVersion(sessions_.at(*head))) {
          head = it;
        }
      }
      if (head == wait_q_.end()) break;
      Session& s = sessions_.at(*head);
      const bool here = AllInHbm(s, g);
      const Status st = Activate(s, g);
      if (st.code() == StatusCode::kBusy) break;
      if (st.ok()) ++(here ? stats_.resumes_hbm : stats_.resumes_restore);
      s.queued = false;  // admitted -- or its KV is lost (NeedsRecompute)
      wait_q_.erase(head);
    }
  }
}

Status Policy::Activate(Session& s, uint32_t gpu) {
  for (BlockId id : s.blocks) {
    for (const Layer& l : blocks_.at(id).layers) {
      if (l.lost) return Status::Internal("KV lost: recompute needed");
    }
  }
  uint64_t need = 0;
  for (BlockId id : s.blocks) {
    Block& b = blocks_.at(id);
    ++b.active[gpu];  // from here on it is never a victim on this GPU
    for (const Layer& l : b.layers) {
      if (!l.gpu[gpu].hbm && !l.gpu[gpu].reserved) need += LayerBytes(b);
    }
  }
  const uint64_t budget = config_.hbm_budget;
  uint64_t& used = stats_.hbm_used[gpu];
  if (need > 0 && used + need > budget) ReclaimHbm(gpu, used + need - budget);
  if (need > 0 && used + need > budget) {  // nothing to restore: never Busy
    for (BlockId id : s.blocks) {
      Block& b = blocks_.at(id);
      --b.active[gpu];
      if (Parked(b)) QueueWrites(b);  // parked again, its park time kept
    }
    return Status::Busy("not enough reclaimable HBM; retry later");
  }
  used += need;
  s.gpu = gpu;
  s.resume_seq = ++seq_;
  bool waiting = false;
  for (BlockId id : s.blocks) {
    Block& b = blocks_.at(id);
    DropDemotes(id);
    for (uint32_t i = 0; i < b.layers.size(); ++i) {
      OnGpu& here = b.layers[i].gpu[gpu];
      if (here.hbm) continue;
      if (Pages(b) == 0) {  // nothing in it yet: present at once, no copy
        here.hbm = true;
        continue;
      }
      waiting = true;
      if (here.reserved) continue;  // already coming back for another session
      here.reserved = true;
      restore_q_.insert({!config_.layout.IsHead(i), s.resume_seq, i, id, gpu});  // heads first
    }
  }
  s.state = waiting ? TrajState::kRestoring : TrajState::kActive;
  return Status::OK();
}

Status Policy::Recompute(TrajId id, uint64_t* from_token, uint32_t gpu) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  const bool stopped = s->state == TrajState::kStale;
  if (!stopped && !(s->state == TrajState::kParked && NeedsRecompute(id))) {
    return Status::InvalidArgument("nothing to recompute");
  }
  if (stopped) {
    gpu = s->gpu;  // recompute where it was running
  } else if (gpu == kAnyGpu) {
    gpu = PickGpu(*s);
  }
  if (gpu >= gpus()) return Status::InvalidArgument("no such GPU");
  auto lost = [](const Block& b) {
    return std::any_of(b.layers.begin(), b.layers.end(), [](const Layer& l) { return l.lost; });
  };
  // The first block whose KV can't be used; it and all after it attended to it.
  const size_t n = s->blocks.size();
  size_t first = n;
  uint64_t newest = 0, offset = 0, from = 0;
  for (size_t i = 0; i < n; ++i) {
    const Block& b = blocks_.at(s->blocks[i]);
    if (Stale(b) || lost(b) || b.version < newest) {
      first = i;
      from = offset;
      break;
    }
    newest = std::max(newest, b.version);
    offset += b.tokens;
  }
  if (first == n) {
    // Every block was recomputed by another member already: just come back.
    if (!stopped) return Status::InvalidArgument("nothing to recompute");
    from = offset;
  }
  for (size_t i = first; i < n; ++i) {  // a landing copy would bring old bytes back
    if (blocks_.at(s->blocks[i]).inflight > 0) {
      return Status::Busy("copies of its old KV still in flight; Tick and retry");
    }
  }
  // HBM it needs on gpu: the reset blocks in full, plus restores of the blocks before.
  auto need_bytes = [&] {
    uint64_t need = 0;
    for (size_t i = 0; i < n; ++i) {
      const Block& b = blocks_.at(s->blocks[i]);
      for (const Layer& l : b.layers) {
        if (!l.gpu[gpu].hbm && (i >= first || !l.gpu[gpu].reserved)) need += LayerBytes(b);
      }
    }
    return need;
  };
  const uint64_t budget = config_.hbm_budget;
  uint64_t need = need_bytes();
  if (need > 0 && stats_.hbm_used[gpu] + need > budget) {
    ReclaimHbm(gpu, stats_.hbm_used[gpu] + need - budget);
    need = need_bytes();  // the reclaim may have freed some of its own prefix
  }
  if (need > 0 && stats_.hbm_used[gpu] + need > budget) {
    return Status::Busy("not enough reclaimable HBM; retry later");
  }

  if (stopped) {  // out of the batch now: account it as parked, then re-activate
    for (BlockId bid : s->blocks) --blocks_.at(bid).active[gpu];
    s->gpu = kAnyGpu;
    s->state = TrajState::kParked;
  }
  for (size_t i = first; i < n; ++i) {
    Block& b = blocks_.at(s->blocks[i]);
    const BlockId bid = b.id;
    std::erase_if(write_q_, [bid](const WriteKey& k) { return std::get<2>(k) == bid; });
    DropDemotes(bid);
    CancelRestores(b);
    for (uint32_t l = 0; l < b.layers.size(); ++l) {
      Layer& layer = b.layers[l];
      if (layer.host_reserved > 0) Free(b, l, Tier::kHost);  // old KV: never valid again
      if (layer.disk_held > 0) Free(b, l, Tier::kDisk);
      for (uint32_t g = 0; g < gpus(); ++g) {  // old copies on other GPUs too
        if (g != gpu && layer.gpu[g].hbm) Free(b, l, Tier::kHbm, g);
      }
      layer.lost = false;
      if (!layer.gpu[gpu].hbm) {  // the caller prefills into fresh pages
        layer.gpu[gpu].hbm = true;
        stats_.hbm_used[gpu] += LayerBytes(b);
      }
    }
    b.version = gpu_version_[gpu];  // recomputed with that GPU's weights
  }
  Status st = Activate(*s, gpu);  // room was checked: never Busy here
  if (!st.ok()) return st;
  ++stats_.recomputes;
  if (!stopped) ++stats_.resumes_lost;  // a parked session's KV was gone: counted once, here
  stats_.recompute_tokens += TokensOf(id) - std::min<uint64_t>(from, TokensOf(id));
  if (from_token != nullptr) *from_token = from;
  return Status::OK();
}

Status Policy::Finish(TrajId id, std::vector<VersionSpan>* spans) {
  Session* s = FindSession(id);
  if (s == nullptr) return Status::NotFound("no such trajectory");
  if (spans != nullptr) *spans = std::move(s->spans);
  const uint32_t leased = s->gpu;
  if (s->queued) std::erase(wait_q_, id);
  const std::vector<BlockId> blocks = std::move(s->blocks);
  sessions_.erase(id);
  for (BlockId bid : blocks) {
    Block& b = blocks_.at(bid);
    std::erase(b.users, id);
    if (leased != kAnyGpu) --b.active[leased];
    if (!Alive(b)) {
      std::erase_if(restore_q_, [bid](const RestoreKey& k) { return std::get<3>(k) == bid; });
      std::erase_if(write_q_, [bid](const WriteKey& k) { return std::get<2>(k) == bid; });
      DropDemotes(bid);
      MaybeRetire(b);  // may erase b
    } else if (leased != kAnyGpu && Parked(b)) {
      Park(b);  // the others on it are all parked
    }
  }
  if (auto g = group_of_.find(id); g != group_of_.end()) {  // a group member
    const TrajId prompt = g->second;
    group_of_.erase(g);
    Group& group = groups_.at(prompt);
    if (--group.running == 0) {  // the last one: the prompt's KV goes too
      const bool holder = group.holder;
      groups_.erase(prompt);
      if (holder) (void)Finish(prompt);
    }
  }
  return Status::OK();
}

void Policy::MaybeRetire(Block& b) {
  if (Alive(b) || b.inflight != 0) return;
  for (uint32_t i = 0; i < b.layers.size(); ++i) {
    Layer& l = b.layers[i];
    for (uint32_t g = 0; g < gpus(); ++g) {
      DropReservation(b, l, g);  // a queued restore that never ran
      if (l.gpu[g].hbm) Free(b, i, Tier::kHbm, g);
    }
    if (l.host_reserved > 0) Free(b, i, Tier::kHost);
    if (l.disk_held > 0) Free(b, i, Tier::kDisk);
  }
  blocks_.erase(b.id);
}

// ---- making room ------------------------------------------------------------------------

uint64_t Policy::ReclaimHbm(uint32_t gpu, uint64_t bytes) {
  std::vector<Block*> victims;  // not in use on this GPU (it may be elsewhere)
  for (auto& [id, b] : blocks_) {
    if (Alive(b) && b.active[gpu] == 0) victims.push_back(&b);
  }
  // Newest KV first (RL: the oldest is nearest max_staleness -- keep it
  // ready to resume and finish), then longest parked.
  std::sort(victims.begin(), victims.end(), [](const Block* a, const Block* b) {
    return a->version != b->version ? a->version > b->version : a->park_seq < b->park_seq;
  });
  uint64_t freed = 0;
  for (Block* b : victims) {
    // Page tables are shared across layers: a page slot is free only once
    // every layer has left. So a block leaves this GPU whole, or not at all.
    bool here = false, clean = true;
    for (const Layer& l : b->layers) {
      if (!l.gpu[gpu].hbm) continue;
      here = true;
      clean = clean && Clean(*b, l, gpu);
    }
    if (!here) continue;
    if (!clean) {
      ++stats_.skipped_unclean;  // a copy isn't done: skip, never block
      continue;
    }
    for (uint32_t i = 0; i < b->layers.size(); ++i) {
      if (!b->layers[i].gpu[gpu].hbm) continue;
      freed += LayerBytes(*b);
      Free(*b, i, Tier::kHbm, gpu);
    }
    if (freed >= bytes) break;
  }
  // Not enough clean KV. A parked block whose write-through to host is only
  // queued (the host tier has room for it) becomes clean in ~100 ms: never
  // drop it -- its writes jump the queue, and the caller gets Busy and
  // retries. Dropping it would cost a full recompute (~1 s per 20K tokens)
  // for a copy that was about to land.
  //
  // Host room is promised ONCE: every block counted here, and every write
  // expedited earlier (park_seq 0, still queued), takes its share of the free
  // host space. Checking each block alone against the same free space would
  // wait on copies that can never all run (host nearly full): reclaim would
  // say Busy forever.
  const uint64_t pb = config_.layout.PageBytes();
  auto missing_bytes = [&](const Block& b, const Layer& l) -> uint64_t {
    const uint32_t pages = Pages(b);
    if (l.host_pages >= pages || l.disk_pages >= pages) return 0;
    return pages > l.host_reserved ? uint64_t{pages - l.host_reserved} * pb : 0;
  };
  std::vector<uint64_t> promised(arenas_, 0);
  std::set<BlockId> expedited;
  for (const WriteKey& k : write_q_) {
    if (std::get<0>(k) != 0) continue;  // only writes already expedited
    expedited.insert(std::get<2>(k));
    const Block& b = blocks_.at(std::get<2>(k));
    promised[b.arena] += missing_bytes(b, b.layers[static_cast<uint32_t>(-std::get<1>(k))]);
  }
  const uint64_t now_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  const uint64_t wait_ns = config_.max_copy_wait_ms * 1'000'000;
  auto copy_coming = [&](const Block& b) {
    if (config_.max_copy_wait_ms == 0) return false;
    // waited long enough: a recompute now beats stalling the GPU's batch longer
    if (b.expedited_ns != 0 && now_ns - b.expedited_ns > wait_ns) return false;
    // promised already and first in line -- but if no copy at all is in
    // flight, its write isn't running (blocked some other way): waiting
    // frees nothing, so it may be dropped (liveness: never Busy forever)
    if (expedited.count(b.id) != 0) return inflight_ > 0;
    uint64_t missing = 0;
    for (const Layer& l : b.layers) {
      if (l.gpu[gpu].hbm) missing += missing_bytes(b, l);
    }
    const uint64_t used = stats_.host_used[b.arena] + promised[b.arena];
    if (missing == 0 || used + missing > config_.host_budget) return false;
    promised[b.arena] += missing;
    return true;
  };
  // Only when the host tier is full (its copies can't run) does waiting free
  // nothing: then drop parked KV -- same order -- and mark it lost: Recompute
  // re-prefills it when its session resumes, instead of every session waiting
  // on HBM that never frees. A block mid-copy or being read is skipped: it is
  // about to become clean anyway.
  for (Block* b : victims) {
    if (freed >= bytes) break;
    if (!Parked(*b)) continue;
    bool here = false, busy = false;
    for (const Layer& l : b->layers) {
      const OnGpu& o = l.gpu[gpu];
      if (!o.hbm) continue;
      here = true;
      busy = busy || o.restoring || o.reading > 0 || (l.copying_down && l.write_gpu == gpu);
    }
    if (!here || busy) continue;
    if (copy_coming(*b)) {
      if (b->expedited_ns == 0) b->expedited_ns = now_ns;
      Expedite(*b);
      continue;
    }
    const BlockId id = b->id;
    std::erase_if(write_q_, [id](const WriteKey& k) { return std::get<2>(k) == id; });  // its source goes away
    const uint32_t pages = Pages(*b);
    for (uint32_t i = 0; i < b->layers.size(); ++i) {
      Layer& l = b->layers[i];
      if (!l.gpu[gpu].hbm) continue;
      freed += LayerBytes(*b);
      Free(*b, i, Tier::kHbm, gpu);
      if (!OnAnyGpu(l) && l.host_pages < pages && l.disk_pages < pages) l.lost = true;
    }
    ++stats_.lost_drops;
  }
  stats_.hbm_freed += freed;
  return freed;
}

bool Policy::MakeHostRoom(uint32_t arena, uint64_t need, BlockId requester) {
  const uint64_t budget = config_.host_budget;
  uint64_t& used = stats_.host_used[arena];
  if (used + need <= budget) return true;

  std::vector<Block*> order;
  for (auto& [id, b] : blocks_) {
    // Never the requester: dropping its own copies to write its own pages is churn.
    if (Alive(b) && b.arena == arena && id != requester) order.push_back(&b);
  }
  std::sort(order.begin(), order.end(), [](const Block* a, const Block* b) {
    const bool pa = Parked(*a), pb = Parked(*b);
    return pa != pb ? !pa : a->park_seq > b->park_seq;
  });
  for (Block* b : order) {  // 1. duplicates: still in some HBM, or already on SSD
    for (uint32_t i = 0; i < b->layers.size() && used + need > budget; ++i) {
      Layer& l = b->layers[i];
      if (l.host_reserved == 0 || l.copying_down || l.demoting || Restoring(l)) continue;
      if (OnAnyGpu(l) || l.disk_pages >= Pages(*b)) {
        Free(*b, i, Tier::kHost);
        ++stats_.dup_drops;
      }
    }
    if (used + need <= budget) return true;
  }
  uint64_t shortfall = used + need - budget;
  if (!config_.ssd) return false;  // nowhere to demote to: write-through waits for room
  uint64_t& pending = pending_demote_bytes_[arena];
  if (shortfall <= pending) return false;  // enough already on its way
  shortfall -= pending;
  std::vector<DemoteKey> cands;  // 2. demote parked blocks: tails before heads
  for (auto& [id, b] : blocks_) {
    if (!Parked(b) || !Alive(b) || b.arena != arena) continue;
    for (uint32_t i = 0; i < b.layers.size(); ++i) {
      const Layer& l = b.layers[i];
      if (!OnAnyGpu(l) && l.host_pages >= Pages(b) && !l.demoting) {
        cands.push_back({config_.layout.IsHead(i), b.park_seq, -static_cast<int64_t>(i), id});
      }
    }
  }
  std::sort(cands.begin(), cands.end());
  for (const DemoteKey& k : cands) {
    if (shortfall == 0) break;
    if (!demote_q_.insert(k).second) continue;
    const uint64_t bytes = LayerBytes(blocks_.at(std::get<3>(k)));
    pending += bytes;
    shortfall -= std::min(shortfall, bytes);
  }
  return false;
}

// ---- copies -------------------------------------------------------------------------------

std::vector<Action> Policy::Pump() {
  AdmitWaiting();
  std::vector<Action> copies;
  const uint64_t pb = config_.layout.PageBytes();
  std::vector<bool> writes_blocked(arenas_, false);
  std::vector<RestoreKey> deferred;  // restores waiting for a write-through
  while (inflight_ < config_.max_inflight) {
    if (!restore_q_.empty()) {  // 1. restores: someone is waiting on them
      const auto [is_tail, seq, layer, id, gpu] = *restore_q_.begin();
      Block& b = blocks_.at(id);
      Layer& l = b.layers[layer];
      const uint32_t pages = Pages(b);
      Tier from;
      const uint32_t peer = PeerSource(b, l, gpu);
      if (peer != kAnyGpu) {
        from = Tier::kHbm;  // straight from another GPU's HBM: NVLink, no host round trip
      } else if (l.host_pages >= pages) {
        from = Tier::kHost;
      } else if (l.disk_pages >= pages) {
        from = Tier::kDisk;
      } else if (IdleSource(b, l) != kAnyGpu) {
        deferred.push_back(*restore_q_.begin());  // still only in another GPU's HBM:
        restore_q_.erase(restore_q_.begin());     // wait for its write-through
        continue;
      } else {
        restore_q_.erase(restore_q_.begin());
        l.lost = true;  // no copy anywhere
        DropReservation(b, l, gpu);
        continue;
      }
      restore_q_.erase(restore_q_.begin());
      l.gpu[gpu].restoring = true;
      ++b.inflight;
      ++inflight_;
      ++stats_.copies_up;
      Action copy{ActionKind::kCopy, {id, layer, 0, pages}, from, Tier::kHbm, gpu, b.arena};
      if (from == Tier::kHbm) {
        copy.from_gpu = peer;
        ++l.gpu[peer].reading;  // its copy stays until this lands
        ++stats_.copies_peer;
      }
      copies.push_back(copy);
      continue;
    }
    if (!demote_q_.empty()) {  // 2. demotions: a write is waiting for room
      const auto [is_head, seq, neg_layer, id] = *demote_q_.begin();
      demote_q_.erase(demote_q_.begin());
      Block& b = blocks_.at(id);
      const uint32_t layer = static_cast<uint32_t>(-neg_layer);
      Layer& l = b.layers[layer];
      if (OnAnyGpu(l) || Restoring(l) || l.host_pages < Pages(b)) {  // situation changed
        uint64_t& pending = pending_demote_bytes_[b.arena];
        pending -= std::min(pending, LayerBytes(b));
        continue;
      }
      l.demoting = true;
      ++b.inflight;
      ++inflight_;
      ++stats_.demotions;
      copies.push_back({ActionKind::kCopy, {id, layer, 0, Pages(b)}, Tier::kHost, Tier::kDisk, 0, b.arena});
      continue;
    }
    if (!write_q_.empty()) {  // 3. write-through: background
      auto it = std::find_if(write_q_.begin(), write_q_.end(), [&](const WriteKey& k) {
        return !writes_blocked[blocks_.at(std::get<2>(k)).arena];
      });
      if (it == write_q_.end()) break;
      const auto [seq, neg_layer, id] = *it;
      Block& b = blocks_.at(id);
      const uint32_t layer = static_cast<uint32_t>(-neg_layer);
      Layer& l = b.layers[layer];
      const uint32_t pages = Pages(b);
      const uint32_t src = IdleSource(b, l);  // a GPU holding it that nobody writes on
      if (src == kAnyGpu || l.copying_down || l.host_pages >= pages) {
        write_q_.erase(it);  // in use everywhere it is, freed, or already copied
        continue;
      }
      const uint64_t need = pages > l.host_reserved ? uint64_t{pages - l.host_reserved} * pb : 0;
      if (!MakeHostRoom(b.arena, need, id)) {
        writes_blocked[b.arena] = true;  // retry when demotions free space
        continue;
      }
      write_q_.erase(it);
      stats_.host_used[b.arena] += need;
      l.host_reserved = std::max(l.host_reserved, pages);
      l.copying_down = true;
      l.write_gpu = src;
      l.copy_limit = pages;
      ++b.inflight;
      ++inflight_;
      copies.push_back({ActionKind::kCopy, {id, layer, l.host_pages, pages - l.host_pages},
                        Tier::kHbm, Tier::kHost, src, b.arena});
      continue;
    }
    break;
  }
  restore_q_.insert(deferred.begin(), deferred.end());
  std::vector<Action> out = std::move(frees_);  // frees are instant: they go first
  frees_.clear();
  out.insert(out.end(), copies.begin(), copies.end());
  return out;
}

void Policy::Promote(const Block& b, uint32_t gpu) {
  for (TrajId u : b.users) {
    Session& s = sessions_.at(u);
    if (s.state == TrajState::kRestoring && s.gpu == gpu && AllInHbm(s, gpu)) {
      s.state = TrajState::kActive;
    }
  }
}

void Policy::OnCopyDone(const Action& a, bool ok) {
  if (inflight_ > 0) --inflight_;
  Block* b = FindBlock(a.chunk.traj);
  if (b == nullptr) return;
  if (b->inflight > 0) --b->inflight;
  Layer& l = b->layers[a.chunk.layer];
  const uint32_t pages = Pages(*b);
  const uint64_t pb = config_.layout.PageBytes();

  if (a.from == Tier::kHbm && a.to == Tier::kHost) {  // write-through landed
    l.copying_down = false;
    // Appends while it flew (copy_limit) may have dirtied its last page.
    const uint32_t end = a.chunk.first_page + a.chunk.num_pages;
    if (ok) {
      l.host_pages = std::max(l.host_pages, std::min(end, l.copy_limit));
      ++stats_.copies_down;
    }
    if (ok && Alive(*b) && IdleSource(*b, l) != kAnyGpu && l.host_pages < pages) {
      write_q_.insert({b->park_seq, -static_cast<int64_t>(a.chunk.layer), b->id});
    }
  } else if (a.from == Tier::kHost && a.to == Tier::kDisk) {  // demotion landed
    l.demoting = false;
    uint64_t& pending = pending_demote_bytes_[b->arena];
    pending -= std::min(pending, uint64_t{a.chunk.num_pages} * pb);
    if (ok) {
      if (a.chunk.num_pages > l.disk_held) {  // space grows only past what's held
        stats_.disk_used += uint64_t{a.chunk.num_pages - l.disk_held} * pb;
        l.disk_held = a.chunk.num_pages;
      }
      l.disk_pages = a.chunk.num_pages;
      if (!Restoring(l) && Alive(*b)) Free(*b, a.chunk.layer, Tier::kHost);
    }
  } else if (a.to == Tier::kHbm) {  // restore landed on a.gpu
    if (a.from == Tier::kHbm && l.gpu[a.from_gpu].reading > 0) --l.gpu[a.from_gpu].reading;
    OnGpu& here = l.gpu[a.gpu];
    here.restoring = false;
    if (ok) {
      here.hbm = true;
      here.reserved = false;  // the reservation became the real thing
      Promote(*b, a.gpu);
    } else {
      DropReservation(*b, l, a.gpu);
      l.lost = true;
    }
  }
  if (Alive(*b) && Parked(*b) && Stale(*b)) DropStale(*b);  // what was mid-copy at the bump
  MaybeRetire(*b);
}

// ---- queries ------------------------------------------------------------------------------

bool Policy::LayerInHbm(TrajId id, uint32_t layer) const {
  const Session* s = FindSession(id);
  if (s == nullptr || s->gpu == kAnyGpu) return false;
  for (BlockId b : s->blocks) {
    if (!blocks_.at(b).layers[layer].gpu[s->gpu].hbm) return false;
  }
  return true;
}

uint64_t Policy::LayersInHbm(TrajId id, uint32_t gpu) const {
  const Session* s = FindSession(id);
  if (s == nullptr || gpu >= gpus()) return 0;
  uint64_t n = 0;
  for (BlockId b : s->blocks) {
    for (const Layer& l : blocks_.at(b).layers) n += l.gpu[gpu].hbm;
  }
  return n;
}

TrajState Policy::StateOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? TrajState::kFinished : s->state;
}

uint32_t Policy::GpuOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? kAnyGpu : s->gpu;
}

uint32_t Policy::HomeArenaOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? 0 : s->home_arena;
}

bool Policy::NeedsRecompute(TrajId id) const {
  const Session* s = FindSession(id);
  if (s == nullptr) return false;
  if (s->state == TrajState::kStale) return true;
  for (BlockId b : s->blocks) {
    for (const Layer& l : blocks_.at(b).layers) {
      if (l.lost) return true;
    }
  }
  return false;
}

const std::vector<BlockId>* Policy::BlocksOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? nullptr : &s->blocks;
}

const std::vector<VersionSpan>* Policy::SpansOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? nullptr : &s->spans;
}

const std::vector<int32_t>* Policy::TokenIdsOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? nullptr : &s->token_ids;
}

uint64_t Policy::BlockTokens(BlockId id) const {
  const Block* b = FindBlock(id);
  return b == nullptr ? 0 : b->tokens;
}

uint64_t Policy::BlockBytes(BlockId id) const {
  const Block* b = FindBlock(id);
  return b == nullptr ? 0 : LayerBytes(*b) * b->layers.size();
}

uint64_t Policy::BlockBytesIn(BlockId id, uint32_t gpu) const {
  const Block* b = FindBlock(id);
  if (b == nullptr || gpu >= gpus()) return 0;
  uint64_t n = 0;
  for (const Layer& l : b->layers) n += l.gpu[gpu].hbm;
  return n * LayerBytes(*b);
}

uint64_t Policy::TokensOf(TrajId id) const {
  const Session* s = FindSession(id);
  return s == nullptr ? 0 : s->prefix_tokens + blocks_.at(id).tokens;
}

}  // namespace sunlight::trajectory
