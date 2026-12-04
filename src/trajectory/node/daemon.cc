#include "trajectory/node/daemon.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace sunlight::trajectory::node {

namespace {
void Fill(Reply* rp, const Status& s) {
  rp->code = s.code();
  std::strncpy(rp->msg, s.message().c_str(), sizeof(rp->msg) - 1);
}
}  // namespace

Status NodeDaemon::Create(DaemonConfig config, const GpuFactory& make_gpu,
                          std::unique_ptr<NodeDaemon>* out) {
  config.policy.ssd = !config.disk.path.empty();
  std::unique_ptr<NodeDaemon> d(new NodeDaemon(std::move(config)));
  const DaemonConfig& c = d->config_;
  const uint64_t page = c.policy.layout.PageBytes();

  std::vector<HostTier*> hosts;
  for (uint32_t a = 0; a < d->policy_.arenas(); ++a) {
    const int numa = a < c.arena_numa.size() ? c.arena_numa[a] : -1;
    d->hosts_.push_back(std::make_unique<HostTier>(c.policy.host_budget, page, numa));
    if (d->hosts_.back()->base() == nullptr) return Status::ResourceExhausted("host arena allocation failed");
    hosts.push_back(d->hosts_.back().get());
  }
  // ---- startup checks: what silently makes a node slow, or fails later ----
  const uint64_t pinned = c.policy.host_budget * d->policy_.arenas();
  if (NumaArena::MemlockLimit() < pinned) {
    d->warnings_ += "memlock limit is " + std::to_string(NumaArena::MemlockLimit() >> 20) +
                    " MiB but the host arenas need " + std::to_string(pinned >> 20) +
                    " MiB pinned: pinning will fail (raise it: ulimit -l unlimited)\n";
  }
  for (uint32_t a = 0; a < d->hosts_.size(); ++a) {
    const NumaArena* arena = d->hosts_[a]->arena();
    if (arena == nullptr) continue;
    if (!arena->huge_pages()) {
      d->warnings_ += "arena " + std::to_string(a) +
                      ": no HugePages reserved (vm.nr_hugepages): pinning is slow, GPU TLB pressure high\n";
    }
    if (arena->numa() >= 0 && !arena->bound()) {
      d->warnings_ += "arena " + std::to_string(a) + ": not bound to NUMA " + std::to_string(arena->numa()) +
                      " (mbind failed): pages may land on the wrong socket\n";
    }
  }
  if (!d->warnings_.empty()) {
    if (c.strict) return Status::ResourceExhausted("node daemon startup checks failed:\n" + d->warnings_);
    std::fprintf(stderr, "node daemon: %s", d->warnings_.c_str());
  }
  if (!c.disk.path.empty()) {
    d->disk_ = store::MakeDiskBackend(c.disk);
    if (d->disk_ == nullptr) return Status::InvalidArgument("unknown disk backend: " + c.disk.backend);
    Status s = d->disk_->Open();
    if (!s.ok()) return s;
  }
  d->gpu_client_.reset(new std::atomic<uint32_t>[d->policy_.gpus()]);
  for (uint32_t g = 0; g < d->policy_.gpus(); ++g) d->gpu_client_[g].store(UINT32_MAX);
  for (uint32_t g = 0; g < d->policy_.gpus(); ++g) {
    std::unique_ptr<PooledKv> dev;
    Status s = make_gpu(g, hosts, &dev);
    if (!s.ok()) return s;
    NodeDaemon* self = d.get();
    dev->OnReady([self, g](BlockId b, uint32_t l, uint32_t ev) { self->Notify(g, b, l, ev); });
    d->devices_.push_back(std::move(dev));
  }
  std::vector<DeviceKv*> peers;  // every GPU, for GPU -> GPU restores
  for (const auto& dev : d->devices_) peers.push_back(dev.get());
  for (const auto& dev : d->devices_) {
    auto down = std::make_unique<Mover>(c.policy.layout, dev.get(), hosts, d->disk_.get(), peers);
    auto up = std::make_unique<Mover>(c.policy.layout, dev.get(), hosts, d->disk_.get(), peers);
    d->pipelines_.push_back(std::make_unique<Pipeline>(down.get(), up.get()));
    d->movers_.push_back(std::move(down));
    d->movers_.push_back(std::move(up));
  }
  for (uint32_t i = 0; i < c.clients; ++i) {
    std::unique_ptr<Segment> seg;
    Status s = Segment::Create(ChannelName(c.node, i), &seg);
    if (!s.ok()) return s;
    d->channels_.push_back(std::move(seg));
  }
  d->dead_.assign(c.clients, false);
  d->died_ms_.assign(c.clients, 0);
  d->started_ms_ = NowMs();
  d->thread_ = std::thread(&NodeDaemon::Serve, d.get());
  *out = std::move(d);
  return Status::OK();
}

NodeDaemon::~NodeDaemon() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  pipelines_.clear();  // stop the copy threads before the movers and devices go
}

bool NodeDaemon::Push(Channel* ch, const Reply& rp) {
  while (!ch->replies.Push(rp)) {  // the engine is slow to read: wait, unless stopping
    if (stop_.load(std::memory_order_relaxed)) return false;
    std::this_thread::yield();
  }
  return true;
}

void NodeDaemon::Serve() {
  uint64_t last_check = 0;
  Request rq;
  Reply rp;
  uint32_t idle = 0;  // empty passes in a row
  while (!stop_.load(std::memory_order_relaxed)) {
    const uint64_t now = NowMs();
    bool busy = false;
    for (uint32_t i = 0; i < channels_.size(); ++i) {
      Channel* ch = channels_[i]->get();
      ch->daemon_beat_ms.store(now, std::memory_order_relaxed);
      while (!dead_[i] && ch->requests.Pop(&rq)) {
        busy = true;
        rp = Reply{};
        rp.seq = rq.seq;
        Handle(i, rq, &rp);
        if (!Push(ch, rp)) return;
      }
    }
    busy |= Tick();
    if (now >= last_check + 100) {
      CheckClients();
      sched_.Tick(Loads(), now);  // roles step back when their work dries up
      last_check = now;
    }
    // Spin a while after work (a reply's next request comes in microseconds),
    // then sleep: a Linux sleep_for(20us) really sleeps ~60-80us.
    if (busy) {
      idle = 0;
    } else if (++idle < 20000) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

bool NodeDaemon::EnsureSlots(TrajId id) {
  const uint32_t gpu = policy_.GpuOf(id);
  const std::vector<BlockId>* blocks = policy_.BlocksOf(id);
  if (gpu >= devices_.size() || blocks == nullptr) return true;
  bool ok = true;
  for (BlockId b : *blocks) {
    // The Policy keeps HBM within budget (= the pool), but a block it reclaimed
    // gives its slots back only once every layer's copy down has finished
    // (PooledKv::Release). Until then the pool can be short for a moment.
    ok &= devices_[gpu]->Ensure(b, config_.policy.layout.PagesFor(policy_.BlockTokens(b)));
  }
  return ok;
}

void NodeDaemon::Notify(uint32_t gpu, BlockId block, uint32_t layer, uint32_t event) {
  Note note;
  note.gpu = gpu;
  note.layer = layer;
  note.block = block;
  note.event = event;
  Post(gpu, note);
}

void NodeDaemon::Post(uint32_t gpu, const Note& note) {
  const uint32_t client = gpu < policy_.gpus() ? gpu_client_[gpu].load(std::memory_order_acquire) : UINT32_MAX;
  if (client >= channels_.size()) return;  // nobody attached: nobody waits
  std::lock_guard<std::mutex> lock(notes_mu_);
  Channel* ch = channels_[client]->get();
  while (!ch->notes.Push(note)) {  // the engine is slow to read: wait, unless stopping
    if (stop_.load(std::memory_order_relaxed) || dead_[client]) return;
    std::this_thread::yield();
  }
}

std::vector<GpuLoad> NodeDaemon::Loads() const {
  std::vector<GpuLoad> load(policy_.gpus());
  for (uint32_t g = 0; g < load.size(); ++g) {
    load[g].arena = config_.policy.gpu_arena[g];
    load[g].attached = devices_[g]->attached();
    const uint64_t used = policy_.stats().hbm_used[g], budget = config_.policy.hbm_budget;
    load[g].hbm_free = budget > used ? budget - used : 0;
  }
  for (const auto& [id, t] : turns_) {
    if (t.gpu >= load.size()) continue;
    if (t.prefill > 0) {
      load[t.gpu].prefill_tokens += t.prefill;
    } else {
      ++load[t.gpu].decodes;
    }
  }
  return load;
}

Ask NodeDaemon::AskFor(TrajId id, uint64_t prefill_tokens) const {
  Ask ask;
  ask.home_arena = policy_.HomeArenaOf(id);
  ask.prefill_tokens = prefill_tokens;
  ask.resident.assign(policy_.gpus(), 0);
  if (const std::vector<BlockId>* blocks = policy_.BlocksOf(id)) {
    for (BlockId b : *blocks) {
      ask.bytes += policy_.BlockBytes(b);
      for (uint32_t g = 0; g < policy_.gpus(); ++g) ask.resident[g] += policy_.BlockBytesIn(b, g);
    }
  }
  return ask;
}

Ask NodeDaemon::AskNew(uint64_t tokens, const std::vector<BlockId>& prefix) const {
  Ask ask;
  ask.resident.assign(policy_.gpus(), 0);
  uint64_t prefix_tokens = 0;
  for (BlockId b : prefix) {
    prefix_tokens += policy_.BlockTokens(b);
    ask.bytes += policy_.BlockBytes(b);
    for (uint32_t g = 0; g < policy_.gpus(); ++g) ask.resident[g] += policy_.BlockBytesIn(b, g);
  }
  ask.bytes += config_.policy.layout.Bytes(tokens > prefix_tokens ? tokens - prefix_tokens : 0);
  return ask;
}

uint32_t NodeDaemon::Fallback(uint32_t exclude) const {
  const std::vector<GpuLoad> load = Loads();
  uint32_t pick = 0;
  bool found = false;
  for (uint32_t g = 0; g < load.size(); ++g) {
    if (g == exclude || !load[g].attached) continue;
    if (!found || load[g].hbm_free > load[pick].hbm_free) pick = g;
    found = true;
  }
  return pick;
}

void NodeDaemon::Track(TrajId id, uint64_t prefill_tokens) {
  const uint32_t gpu = policy_.GpuOf(id);
  if (gpu == Policy::kAnyGpu) {  // parked, queued or finished: on no GPU
    turns_.erase(id);
    return;
  }
  turns_[id] = {gpu, prefill_tokens};
}

void NodeDaemon::FitHbm(uint32_t gpu) {
  if (gpu >= policy_.gpus()) return;
  const uint64_t used = policy_.stats().hbm_used[gpu], budget = config_.policy.hbm_budget;
  if (used > budget) policy_.ReclaimHbm(gpu, used - budget);
}

void NodeDaemon::Handle(uint32_t client, const Request& rq, Reply* rp) {
  const uint32_t any = Policy::kAnyGpu;
  Status s;
  switch (rq.op) {
    case Op::kOpen: {  // COLD: a new trajectory's prefill
      const std::vector<BlockId> prefix(rq.ids, rq.ids + std::min(rq.count, kMaxIds));
      uint64_t prefix_tokens = 0;
      for (BlockId b : prefix) prefix_tokens += policy_.BlockTokens(b);
      const uint64_t prefill = rq.value > prefix_tokens ? rq.value - prefix_tokens : 0;
      uint32_t gpu = rq.gpu;
      if (gpu == any) {
        Ask ask = AskNew(rq.value, prefix);
        ask.prefill_tokens = prefill;
        gpu = sched_.PlacePrefill(Loads(), ask, NowMs());
        if (gpu == TurnScheduler::kNone) gpu = Fallback(TurnScheduler::kNone);
      }
      s = policy_.Open(rq.traj, rq.value, prefix, gpu);
      FitHbm(gpu);
      EnsureSlots(rq.traj);
      Track(rq.traj, prefill);
      break;
    }
    case Op::kAppend:
      s = policy_.Append(rq.traj, rq.value);
      FitHbm(policy_.GpuOf(rq.traj));
      EnsureSlots(rq.traj);
      Track(rq.traj, 0);  // growing by decode: its prefill is done
      break;
    case Op::kRecordTokens:
      s = policy_.RecordTokens(rq.traj, std::vector<int32_t>(rq.tokens, rq.tokens + std::min(rq.count, kMaxTokens)));
      break;
    case Op::kSeal:
      s = policy_.Seal(rq.traj);
      break;
    case Op::kOpenGroup: {
      const std::vector<TrajId> members(rq.ids, rq.ids + std::min(rq.count, kMaxIds));
      uint32_t gpu = rq.gpu;
      if (gpu == any) {  // COLD: the prompt is prefilled once for the whole group
        Ask ask = AskNew(rq.value, {});
        ask.prefill_tokens = rq.value;
        gpu = sched_.PlacePrefill(Loads(), ask, NowMs());
        if (gpu == TurnScheduler::kNone) gpu = Fallback(TurnScheduler::kNone);
      }
      s = policy_.OpenGroup(rq.traj, rq.value, members, gpu);
      if (s.ok()) {
        for (size_t i = 0; i < members.size(); ++i) {
          EnsureSlots(members[i]);
          Track(members[i], i == 0 ? rq.value : 1);  // the prompt's prefill counted once
        }
      }
      FitHbm(gpu);
      break;
    }
    case Op::kPause: {
      const uint32_t gpu = policy_.GpuOf(rq.traj);
      if (rq.count > 0 && gpu < devices_.size()) {  // write-through waits for its last KV write
        s = devices_[gpu]->FenceFrom(reinterpret_cast<const uint8_t*>(rq.tokens),
                                     std::min<size_t>(rq.count, sizeof(rq.tokens)));
      }
      if (s.ok()) s = policy_.Pause(rq.traj);
      Track(rq.traj, 0);
      break;
    }
    case Op::kResume: {  // WARM: the tool returned rq.value new tokens
      uint32_t gpu = rq.gpu;
      const bool cold = sched_.Cold(rq.value);
      if (gpu == any) {
        const Ask ask = AskFor(rq.traj, rq.value);
        gpu = cold ? sched_.PlacePrefill(Loads(), ask, NowMs()) : sched_.PlaceDecode(Loads(), ask, NowMs());
        if (gpu == TurnScheduler::kNone) gpu = any;  // nothing has room: the Policy queues it by affinity
      }
      s = policy_.Resume(rq.traj, gpu);
      EnsureSlots(rq.traj);  // destination pages for the restore, if it was admitted
      Track(rq.traj, cold ? rq.value : 0);
      break;
    }
    case Op::kHandoff: {  // prefill done on its GPU: decode elsewhere
      const uint32_t from = policy_.GpuOf(rq.traj);
      if (rq.count > 0 && from < devices_.size()) {
        s = devices_[from]->FenceFrom(reinterpret_cast<const uint8_t*>(rq.tokens),
                                      std::min<size_t>(rq.count, sizeof(rq.tokens)));
      }
      if (s.ok()) s = policy_.Pause(rq.traj);
      if (!s.ok()) break;
      uint32_t to = sched_.PlaceDecode(Loads(), AskFor(rq.traj, 0), NowMs(), from);
      if (to == TurnScheduler::kNone) to = Fallback(from);  // queues there until room frees
      s = policy_.Resume(rq.traj, to);
      if (s.code() == StatusCode::kBusy) s = Status::OK();  // queued: it moves when HBM frees
      EnsureSlots(rq.traj);
      Track(rq.traj, 0);
      break;
    }
    case Op::kFinish: {
      std::vector<VersionSpan> spans;
      s = policy_.Finish(rq.traj, &spans);
      turns_.erase(rq.traj);
      rp->count = static_cast<uint32_t>(std::min<size_t>(spans.size(), kMaxIds));
      std::copy_n(spans.begin(), rp->count, rp->spans);
      break;
    }
    case Op::kSetWeightVersion: {
      const std::vector<TrajId> stale = policy_.SetWeightVersion(rq.value, rq.gpu);
      rp->count = static_cast<uint32_t>(std::min<size_t>(stale.size(), kMaxStale));
      std::copy_n(stale.begin(), rp->count, rp->ids);
      for (TrajId t : stale) {  // the engine running it must stop it this step
        const uint32_t g = policy_.GpuOf(t);
        if (g == Policy::kAnyGpu) continue;  // parked: nobody is decoding it
        Note note;
        note.kind = Note::kStale;
        note.gpu = g;
        note.block = t;
        Post(g, note);
      }
      break;
    }
    case Op::kRecompute: {
      uint64_t from = 0;
      uint32_t gpu = rq.gpu;
      if (gpu == any && policy_.StateOf(rq.traj) == TrajState::kParked) {  // COLD: it is a prefill
        gpu = sched_.PlacePrefill(Loads(), AskFor(rq.traj, policy_.TokensOf(rq.traj)), NowMs());
        if (gpu == TurnScheduler::kNone) gpu = any;
      }
      s = policy_.Recompute(rq.traj, &from, gpu);
      Track(rq.traj, policy_.TokensOf(rq.traj) - std::min(from, policy_.TokensOf(rq.traj)));
      rp->value = from;
      if (s.ok()) {
        FitHbm(policy_.GpuOf(rq.traj));
        EnsureSlots(rq.traj);
      }
      break;
    }
    case Op::kQuery:
      break;
    case Op::kPlace: {  // the turn scheduler's answer, for an engine that routes turns itself
      const std::vector<BlockId>* blocks = rq.traj == 0 ? nullptr : policy_.BlocksOf(rq.traj);
      const bool cold = blocks == nullptr || sched_.Cold(rq.value);  // a new trajectory is a prefill
      const Ask ask = blocks == nullptr ? AskNew(rq.value, {}) : AskFor(rq.traj, cold ? rq.value : 0);
      uint32_t gpu = cold ? sched_.PlacePrefill(Loads(), ask, NowMs()) : sched_.PlaceDecode(Loads(), ask, NowMs());
      if (gpu == TurnScheduler::kNone) {
        // nothing has room now: where most of its KV already is, else the
        // GPU with the most free HBM (the Policy queues it there)
        uint32_t best = TurnScheduler::kNone;
        for (uint32_t g = 0; g < ask.resident.size(); ++g) {
          if (ask.resident[g] > 0 && (best == TurnScheduler::kNone || ask.resident[g] > ask.resident[best])) best = g;
        }
        gpu = best != TurnScheduler::kNone ? best : Fallback(TurnScheduler::kNone);
      }
      rp->value = gpu;
      rp->count = cold ? 1 : 0;  // 1 = a COLD (prefill) turn
      break;
    }
    case Op::kAttach: {
      const uint64_t pool = uint64_t{static_cast<uint32_t>(rq.value)} *
                            config_.policy.layout.PageBytes() * config_.policy.layout.num_layers;
      if (rq.gpu >= devices_.size()) {
        s = Status::InvalidArgument("no such GPU");
      } else if (config_.policy.hbm_budget > pool) {  // the Policy must never count more than fits
        s = Status::InvalidArgument("KV pool smaller than the HBM budget");
      } else {
        std::vector<uint8_t> h;
        s = devices_[rq.gpu]->Attach(static_cast<uint32_t>(rq.value), &h);
        if (s.ok()) {
          rp->count = static_cast<uint32_t>(std::min(h.size(), sizeof(rp->ids)));
          std::memcpy(rp->ids, h.data(), rp->count);
          gpu_client_[rq.gpu].store(client, std::memory_order_release);
        }
      }
      break;
    }
    case Op::kSlots: {  // the session's page table, from page rq.value on
      if (!EnsureSlots(rq.traj)) {
        // a short table would let the engine write KV past its pages: say
        // "busy" instead; the engine retries once reclaimed slots come back
        const uint32_t g = policy_.GpuOf(rq.traj);
        FitHbm(g);
        static auto last = std::chrono::steady_clock::time_point{};
        const auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::seconds(1)) {
          last = now;
          std::fprintf(stderr, "sl_daemon: pool full for traj %llu (needs %u pages): free slots %u of %u; %s\n",
                       static_cast<unsigned long long>(rq.traj),
                       config_.policy.layout.PagesFor(policy_.TokensOf(rq.traj)),
                       g < devices_.size() ? devices_[g]->FreeSlots() : 0u,
                       g < devices_.size() ? devices_[g]->slots() : 0u, policy_.Describe(g).c_str());
        }
        s = Status::Busy("KV pool momentarily full (reclaimed pages still copying down)");
        break;
      }
      const uint32_t gpu = policy_.GpuOf(rq.traj);
      const std::vector<BlockId>* blocks = policy_.BlocksOf(rq.traj);
      if (gpu >= devices_.size() || blocks == nullptr) {
        s = Status::InvalidArgument("not leased to a GPU");
        break;
      }
      std::vector<uint32_t> table;
      for (BlockId b : *blocks) {
        const std::vector<uint32_t> mine = devices_[gpu]->SlotsOf(b);
        table.insert(table.end(), mine.begin(), mine.end());
      }
      const size_t from = std::min<size_t>(rq.value, table.size());
      rp->count = static_cast<uint32_t>(std::min<size_t>(table.size() - from, kMaxStale));
      std::copy_n(table.begin() + static_cast<std::ptrdiff_t>(from), rp->count, rp->ids);
      rp->value = table.size();
      break;
    }
    case Op::kEventHandle: {
      std::vector<uint8_t> h;
      s = rq.gpu < devices_.size() ? devices_[rq.gpu]->EventHandle(static_cast<uint32_t>(rq.value), &h)
                                   : Status::InvalidArgument("no such GPU");
      if (s.ok()) {
        rp->count = static_cast<uint32_t>(std::min(h.size(), sizeof(rp->ids)));
        std::memcpy(rp->ids, h.data(), rp->count);
      }
      break;
    }
  }
  Fill(rp, s);
  rp->state = policy_.StateOf(rq.traj);
  rp->gpu = policy_.GpuOf(rq.traj);
  rp->needs_recompute = policy_.NeedsRecompute(rq.traj) ? 1 : 0;
}

// Every action runs on the pipeline of the GPU it touches; host and SSD
// only work (demotions, their frees) on GPU 0's.
bool NodeDaemon::Tick() {
  bool moved = false;
  for (;;) {
    std::vector<std::vector<Action>> per_gpu(pipelines_.size());
    for (const Action& a : policy_.Pump()) {
      const bool hbm = a.from == Tier::kHbm || a.to == Tier::kHbm;
      per_gpu[hbm ? a.gpu : 0].push_back(a);
    }
    size_t done = 0;
    for (size_t g = 0; g < pipelines_.size(); ++g) {
      if (!per_gpu[g].empty()) pipelines_[g]->Submit(per_gpu[g]);
      for (const Pipeline::Done& d : pipelines_[g]->Poll()) {
        policy_.OnCopyDone(d.action, d.ok);
        ++done;
      }
    }
    if (done == 0) return moved;
    moved = true;
  }
}

// Copies to or from the GPU finish first; write-throughs that read the dead
// engine's KV count as failed (it may have died mid-write; the pool itself stays).
void NodeDaemon::LoseGpu(uint32_t gpu) {
  gpu_client_[gpu].store(UINT32_MAX, std::memory_order_release);
  for (auto& pipe : pipelines_) {  // any GPU's restore may be reading the dead one
    while (pipe->inflight() > 0) {
      for (const Pipeline::Done& d : pipe->Poll(/*wait=*/true)) {
        const Action& a = d.action;
        const bool from_dead = a.from == Tier::kHbm &&
                               (a.to == Tier::kHbm ? a.from_gpu == gpu : a.gpu == gpu);
        policy_.OnCopyDone(a, d.ok && !from_dead);
      }
    }
  }
  policy_.DropGpu(gpu);
  std::erase_if(turns_, [gpu](const auto& t) { return t.second.gpu == gpu; });
  devices_[gpu]->Detach();
}

void NodeDaemon::CheckClients() {
  const uint64_t now = NowMs();
  for (uint32_t i = 0; i < channels_.size(); ++i) {
    Channel* ch = channels_[i]->get();
    const uint64_t beat = ch->client_beat_ms.load(std::memory_order_relaxed);
    if (dead_[i]) {
      if (beat > died_ms_[i]) dead_[i] = false;  // a new engine process took this id
      continue;
    }
    if (beat == 0 || now <= beat + config_.timeout_ms) continue;  // not connected yet, or alive
    dead_[i] = true;
    died_ms_[i] = now;
    Request stale;
    while (ch->requests.Pop(&stale)) {
    }  // never run a dead process's leftovers
    for (uint32_t g = 0; g < devices_.size(); ++g) {
      if (gpu_client_[g].load(std::memory_order_acquire) == i) LoseGpu(g);
    }
  }
}


}  // namespace sunlight::trajectory::node