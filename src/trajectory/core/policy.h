#pragma once

// Trajectory Engine policy: what to copy, free and restore, and when -- for
// every GPU and host arena of a node (one GPU + one arena is the plain case).
//
// KV lives in Blocks: a run of pages stored and moved as one unit. Every
// session owns one block (keyed by the session id) and may sit on a chain of
// shared blocks in front of it. Seal() turns a session's block into a
// read-only shared prefix; later sessions Open on top of it and point at the
// same pages instead of holding copies. Every rule runs per block, so a
// shared block is written through, demoted, restored and freed once, however
// many sessions use it.
//
// Node layout. Each GPU has its own HBM; each CPU socket (NUMA node) has a
// host arena; there is one SSD tier. A block's host and SSD copies live in
// its home arena (the socket of the GPU it was created on); it can be in the
// HBM of several GPUs at once (a GRPO prompt used on two GPUs).
//
// Two tables, two kinds of ownership:
//  - sessions: exclusive. A running session holds a lease on ONE GPU (gpu);
//    a parked one holds none and lives in the pool.
//  - blocks: shared, refcounted. In use on GPU g while any session leased to
//    g uses it (active[g] > 0): never a victim there. Parked once no GPU uses
//    it; retired when the last session on it finishes.

#include <cstdint>
#include <deque>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/status.h"
#include "trajectory/core/types.h"

namespace sunlight::trajectory {

struct PolicyConfig {
  KvLayout layout;
  uint64_t hbm_budget = 0;     // per GPU
  uint64_t host_budget = 0;    // per host arena (socket)
  size_t max_inflight = 8;     // copies in flight, whole node
  uint32_t max_staleness = 0;  // RL: weight versions a KV may lag behind and still be used
  bool ssd = true;             // an SSD tier exists below host (no SSD: never demote)
  // HBM reclaim may wait this long for a parked block's queued host copy
  // instead of dropping it (the caller retries meanwhile, and on the engine
  // side that stalls its GPU's batch): past it, drop and recompute. Bounds
  // the tail latency the wait can add. 0 = never wait.
  uint64_t max_copy_wait_ms = 200;
  // GPU g sits on arena gpu_arena[g]; size = number of GPUs. Default: 1 GPU, 1 arena.
  std::vector<uint32_t> gpu_arena = {0};
};

enum class ActionKind : uint8_t {
  kCopy,
  kFree,
};

struct Action {
  ActionKind kind = ActionKind::kCopy;
  ChunkKey chunk;  // chunk.traj is the block
  Tier from = Tier::kHbm;
  Tier to = Tier::kHost;
  uint32_t gpu = 0;    // the GPU whose HBM is read or written (kHbm side)
  uint32_t from_gpu = 0;  // GPU -> GPU restore (from = to = kHbm): the GPU it is read from
  uint32_t arena = 0;  // the host arena read or written (kHost side; also SSD key space)
  bool operator==(const Action&) const = default;
};

class Policy {
 public:
  explicit Policy(PolicyConfig config);
  uint32_t gpus() const { return static_cast<uint32_t>(config_.gpu_arena.size()); }
  uint32_t arenas() const { return arenas_; }

  // A new session, leased to `gpu`; its home arena is that GPU's socket.
  // prefix: sealed blocks, oldest first, that its KV starts with; tokens
  // counts them too. Prefix blocks not in that GPU's HBM are restored there
  // first: the session starts kRestoring, like a Resume (Busy if no room).
  Status Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix = {}, uint32_t gpu = 0);
  Status Append(TrajId id, uint64_t tokens);
  // The token ids behind the session's KV, appended in order (prompt first).
  // Kept so a stale or lost session can be recomputed without the caller.
  Status RecordTokens(TrajId id, const std::vector<int32_t>& ids);
  // The session's own block becomes a shared prefix (block id == session id)
  // others may Open on. Its tokens must end on a page boundary; no Append
  // after this. It lives while any session on it lives, this one included.
  Status Seal(TrajId id);
  // RL (e.g. GRPO): G rollouts of one prompt, opened on `gpu`. The prompt is
  // stored once as a shared prefix (whole pages; a partial last page goes
  // into each member's own block). Its holder session is internal: never
  // decoded, never reported stale. When the last member finishes, the
  // prompt's KV is freed too.
  Status OpenGroup(TrajId prompt, uint64_t prompt_tokens, const std::vector<TrajId>& members,
                   uint32_t gpu = 0);
  // Members of the group still running; 0 = all done: hand it to the trainer.
  size_t GroupRunning(TrajId prompt) const;

  // Tool call started: the session gives up its GPU lease and joins the pool.
  Status Pause(TrajId id);
  // The tool's observation arrived: lease `gpu` (kAnyGpu: where its KV
  // already is, else its home socket) and restore there now. Busy when that
  // GPU's HBM is short: the session is queued and admitted as HBM frees (on
  // Pump), oldest KV version first, then arrival order -- no need to retry.
  // Calling it again while queued is harmless.
  static constexpr uint32_t kAnyGpu = UINT32_MAX;
  Status Resume(TrajId id, uint32_t gpu = kAnyGpu);
  // spans (optional): the trajectory's version spans, for importance sampling.
  Status Finish(TrajId id, std::vector<VersionSpan>* spans = nullptr);
  // RL: new weights are live. Returns every session whose KV just crossed
  // max_staleness (computed under weights more than that many versions old):
  //  - parked or queued: its KV is dropped from every tier now;
  //  - active or restoring: it becomes kStale at once -- Append is refused
  //    from here on and its queued restores are cancelled, so no decode
  //    token is spent on stale KV. Take it out of the batch this step, then
  //    Recompute or Finish it (its HBM is freed only then: the GPU may
  //    still be reading it).
  // gpu: the GPU whose in-place upload just finished (kAnyGpu: all of them).
  // KV and version spans carry the version of the GPU that computed them;
  // staleness is measured against the version every GPU has reached, so it
  // steps once the last GPU's upload is done (set each GPU, or all at once).
  std::vector<TrajId> SetWeightVersion(uint64_t v, uint32_t gpu = kAnyGpu);
  // A GPU's HBM is gone (its engine process died). Every copy there
  // vanishes -- nothing to release -- and sessions leased there go back to
  // the pool: their KV lives on below HBM or on another GPU if it was copied
  // there, else they report NeedsRecompute. Parked sessions are untouched.
  // Call only once no copy to or from that GPU is in flight.
  void DropGpu(uint32_t gpu);
  // RL: bring a stale (or KV-lost) session back under the current weights,
  // on its leased GPU (or `gpu` / the kAnyGpu choice if it is parked). Its
  // KV from the first unusable block on -- stale, lost, or computed before a
  // block in front of it was recomputed -- is reset to "in HBM, current
  // version" with every old copy dropped; the caller re-prefills those
  // tokens: *from_token is where that starts. A shared prefix is recomputed
  // once: the first member resets it, the others only their own blocks.
  // Blocks before from_token come back like a Resume. Busy, with nothing
  // changed, while copies of the old KV are in flight or HBM has no room.
  Status Recompute(TrajId id, uint64_t* from_token = nullptr, uint32_t gpu = kAnyGpu);
  uint64_t weight_version() const { return version_; }  // reached by every GPU
  uint64_t WeightVersionOf(uint32_t gpu) const { return gpu_version_[gpu]; }

  // Free parked clean blocks on `gpu` -- whole blocks, every layer: page
  // tables are shared across layers -- until `bytes` are back. Clean = a
  // copy below HBM or in another GPU's HBM. Returns what it freed.
  uint64_t ReclaimHbm(uint32_t gpu, uint64_t bytes);
  void OnCopyDone(const Action& copy, bool ok);
  std::vector<Action> Pump();

  // True once every block of the session has this layer in its GPU's HBM.
  bool LayerInHbm(TrajId id, uint32_t layer) const;
  TrajState StateOf(TrajId id) const;
  bool NeedsRecompute(TrajId id) const;
  // The GPU the session is leased to; kAnyGpu if parked (in the pool).
  uint32_t GpuOf(TrajId id) const;
  uint32_t HomeArenaOf(TrajId id) const;
  // Layers of the session's KV (all its blocks) already in `gpu`'s HBM.
  uint64_t LayersInHbm(TrajId id, uint32_t gpu) const;
  // The session's blocks: prefix first, its own block last. nullptr if unknown.
  const std::vector<BlockId>* BlocksOf(TrajId id) const;
  // Weight version behind each appended token so far. nullptr if unknown.
  const std::vector<VersionSpan>* SpansOf(TrajId id) const;
  const std::vector<int32_t>* TokenIdsOf(TrajId id) const;
  uint64_t TokensOf(TrajId id) const;  // whole session, prefix included; 0 if unknown
  uint64_t BlockTokens(BlockId id) const;  // 0 if unknown
  uint64_t BlockBytes(BlockId id) const;                  // its KV, every layer
  uint64_t BlockBytesIn(BlockId id, uint32_t gpu) const;  // of that, already in gpu's HBM

  struct Stats {
    std::vector<uint64_t> hbm_used;   // per GPU
    std::vector<uint64_t> host_used;  // per arena
    uint64_t disk_used = 0;
    uint64_t copies_down = 0, copies_up = 0, demotions = 0;
    uint64_t hbm_freed = 0, dup_drops = 0, skipped_unclean = 0;
    uint64_t stale_drops = 0;
    uint64_t lost_drops = 0;   // parked KV dropped for HBM room (no clean copy to fall back on)
    // where resumed sessions' KV came from (benchmarks)
    uint64_t resumes_hbm = 0;      // all of it still in HBM: zero copies
    uint64_t resumes_restore = 0;  // some of it copied back up (host / disk / another GPU)
    uint64_t resumes_queued = 0;   // had to wait for HBM first (also counted in one of the two above)
    uint64_t resumes_lost = 0;     // its KV had been dropped: the engine recomputed it (once per resume)
    uint64_t recomputes = 0, recompute_tokens = 0;  // Recompute calls and the tokens they reset
    uint64_t copies_peer = 0;  // restores straight from another GPU's HBM
  };
  const Stats& stats() const { return stats_; }
  std::string Describe(uint32_t gpu) const;  // one line of HBM / host state (diagnostics)
  std::string StatsJson() const;             // every Stats counter, as one JSON object (benchmarks)

 private:
  struct OnGpu {             // one layer of one block, in one GPU's HBM
    bool hbm = false;
    bool reserved = false;   // a restore there is coming: its bytes are counted
    bool restoring = false;  // that restore is in flight
    uint32_t reading = 0;    // GPU -> GPU restores reading this copy: it must stay
  };
  struct Layer {
    std::vector<OnGpu> gpu;     // one per GPU
    bool copying_down = false;  // write-through in flight, from gpu write_gpu
    uint32_t write_gpu = 0;
    bool demoting = false;
    uint32_t host_pages = 0;    // valid pages in the home arena
    uint32_t host_reserved = 0;
    uint32_t disk_pages = 0;
    uint32_t disk_held = 0;
    uint32_t copy_limit = 0;
    bool lost = false;
  };
  struct Block {
    BlockId id = 0;
    uint64_t tokens = 0;
    bool sealed = false;
    uint32_t arena = 0;            // home arena: its host and SSD copies
    std::vector<TrajId> users;     // sessions on this block
    std::vector<uint32_t> active;  // per GPU: users leased there (active, restoring, stale)
    uint64_t park_seq = 0;
    uint32_t inflight = 0;
    uint64_t version = 0;          // weights the oldest KV in it was computed with
    uint64_t expedited_ns = 0;     // when HBM reclaim first waited on its host copy (0 = not waiting)
    std::vector<Layer> layers;
  };
  struct Session {
    TrajId id = 0;
    TrajState state = TrajState::kActive;
    uint32_t gpu = kAnyGpu;        // lease; kAnyGpu = parked in the pool
    uint32_t want_gpu = 0;         // where a queued resume is waiting to go
    uint32_t home_arena = 0;
    std::vector<BlockId> blocks;   // prefix..., own
    uint64_t prefix_tokens = 0;
    uint64_t resume_seq = 0;
    bool queued = false;           // in wait_q_
    std::vector<VersionSpan> spans;  // weight version of every appended token
    std::vector<int32_t> token_ids;  // for recompute without the caller
  };

  // (tail?, resume order, layer, block, gpu): head layers first, then FIFO.
  using RestoreKey = std::tuple<bool, uint64_t, uint32_t, BlockId, uint32_t>;
  using DemoteKey = std::tuple<bool, uint64_t, int64_t, BlockId>;
  using WriteKey = std::tuple<uint64_t, int64_t, BlockId>;

  Block* FindBlock(BlockId id);
  const Block* FindBlock(BlockId id) const;
  Session* FindSession(TrajId id);
  const Session* FindSession(TrajId id) const;
  uint32_t Pages(const Block& b) const { return config_.layout.PagesFor(b.tokens); }
  uint64_t LayerBytes(const Block& b) const { return uint64_t{Pages(b)} * config_.layout.PageBytes(); }
  static bool Parked(const Block& b);  // no GPU uses it
  static bool Alive(const Block& b) { return !b.users.empty(); }
  static bool OnAnyGpu(const Layer& l);
  static bool Restoring(const Layer& l);
  bool Clean(const Block& b, const Layer& l, uint32_t gpu) const;  // may leave gpu's HBM
  bool AllInHbm(const Session& s, uint32_t gpu) const;
  uint32_t IdleSource(const Block& b, const Layer& l) const;  // write-through source
  // A GPU (not `dst`) whose copy of this layer can be read for a GPU -> GPU
  // restore: nothing writes it there. kAnyGpu if none.
  uint32_t PeerSource(const Block& b, const Layer& l, uint32_t dst) const;
  uint64_t KvVersion(const Session& s) const;  // oldest weights behind its KV
  uint32_t PickGpu(const Session& s) const;    // kAnyGpu: where its KV is, else home socket
  Block NewBlock(BlockId id, uint64_t tokens, uint32_t arena) const;

  void Free(Block& b, uint32_t layer, Tier tier, uint32_t gpu = 0);
  void DropReservation(Block& b, Layer& l, uint32_t gpu);
  void QueueWrites(Block& b);
  void Expedite(Block& b);  // its queued write-throughs first (HBM waits on them)
  void DropDemotes(BlockId id);
  bool Stale(const Block& b) const { return b.version + config_.max_staleness < version_; }
  void DropStale(Block& b);  // free every copy not mid-copy; layers become lost
  void AdmitWaiting();       // queued resumes per GPU, oldest KV version first, while HBM allows
  void CancelRestores(Block& b);
  void Release(Session& s);  // drop its GPU lease (blocks it leaves may park)

  Status Activate(Session& s, uint32_t gpu);  // lease gpu: bring every block to its HBM
  void Park(Block& b);           // its last active user anywhere let go
  void Promote(const Block& b, uint32_t gpu);  // a restore landed: sessions waiting there may run
  bool MakeHostRoom(uint32_t arena, uint64_t need, BlockId requester);
  void MaybeRetire(Block& b);

  PolicyConfig config_;
  uint32_t arenas_ = 1;
  std::unordered_map<BlockId, Block> blocks_;
  std::unordered_map<TrajId, Session> sessions_;
  std::set<RestoreKey> restore_q_;
  std::set<DemoteKey> demote_q_;
  std::set<WriteKey> write_q_;
  std::deque<TrajId> wait_q_;  // resumes waiting for HBM, in arrival order (ties)
  struct Group {
    bool holder = false;       // the prompt has a sealed holder session (id = prompt)
    size_t running = 0;
  };
  std::unordered_map<TrajId, Group> groups_;     // by prompt id
  std::unordered_map<TrajId, TrajId> group_of_;  // member -> prompt
  bool IsHolder(TrajId id) const {
    auto it = groups_.find(id);
    return it != groups_.end() && it->second.holder;
  }
  std::vector<Action> frees_;  // emitted on the next Pump
  size_t inflight_ = 0;
  uint64_t seq_ = 0;
  uint64_t version_ = 0;  // weights every GPU has reached: staleness is measured against it
  std::vector<uint64_t> gpu_version_;  // per GPU: the weights it computes with
  std::vector<uint64_t> pending_demote_bytes_;  // per arena
  Stats stats_;
};

}  // namespace sunlight::trajectory
