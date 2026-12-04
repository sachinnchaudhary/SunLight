#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/status.h"
#include "store/disk/disk_backend.h"
#include "trajectory/core/policy.h"
#include "trajectory/node/pooled_kv.h"
#include "trajectory/node/scheduler.h"
#include "trajectory/node/segment.h"
#include "trajectory/tier/host_tier.h"
#include "trajectory/tier/mover.h"
#include "trajectory/tier/pipeline.h"

namespace sunlight::trajectory::node {
    struct DaemonConfig {
        PolicyConfig policy;
        std::vector<int> arena_numa;
        store::DiskConfig disk;
        std::string node = "node";
        uint32_t clients = 1;
        uint64_t timeout_ms = 3000;
        SchedulerConfig scheduler;  // where work goes when the caller names no GPU
        // Startup checks (memlock high enough to pin every host arena, HugePages
        // reserved, arenas bound to their sockets): false = warn on stderr and
        // run anyway; true = refuse to start.
        bool strict = false;
    };

    // Builds GPU `gpu`'s side, once every host arena exists (CUDA: a CudaIpcKv;
    // the pool is made when an engine attaches to that GPU).
    using GpuFactory = std::function<Status(uint32_t gpu, const std::vector<HostTier*>& hosts, std::unique_ptr<PooledKv>* out)>;

    class NodeDaemon {
        public:
        static Status Create(DaemonConfig config, const GpuFactory& make_gpu, std::unique_ptr<NodeDaemon>* out);
        // What the startup checks found; empty when the node is set up right.
        const std::string& warnings() const { return warnings_; }
        std::string StatsJson() const { return policy_.StatsJson(); }  // benchmarks
        ~NodeDaemon();
        NodeDaemon(const NodeDaemon&) = delete;
        NodeDaemon& operator=(const NodeDaemon&) = delete;

        private:
        explicit NodeDaemon(DaemonConfig config)
            : config_(std::move(config)), policy_(config_.policy), sched_(config_.scheduler, policy_.gpus()) {}
        void Serve();
        void Handle(uint32_t client, const Request& rq, Reply* rp);
        bool Tick();
        void FitHbm(uint32_t gpu);
        void CheckClients();  // a silent engine: its GPU's HBM is gone; a reconnect revives it
        void LoseGpu(uint32_t gpu);
        // ---- scheduling: what the daemon knows, as the scheduler's inputs ----
        std::vector<GpuLoad> Loads() const;
        Ask AskFor(TrajId id, uint64_t prefill_tokens) const;  // an existing session
        Ask AskNew(uint64_t tokens, const std::vector<BlockId>& prefix) const;
        uint32_t Fallback(uint32_t exclude) const;  // no room anywhere: the GPU with most free HBM
        void Track(TrajId id, uint64_t prefill_tokens);  // where it runs now, and its pending prefill
        bool Push(Channel* ch, const Reply& rp);
        bool EnsureSlots(TrajId id);  // page slots for every block of a leased session; false = pool full for now
        void Notify(uint32_t gpu, BlockId block, uint32_t layer, uint32_t event);  // pipeline thread
        void Post(uint32_t gpu, const Note& note);  // to the engine attached to gpu

  DaemonConfig config_;
  Policy policy_;
  TurnScheduler sched_;
  struct Turn {
    uint32_t gpu = 0;
    uint64_t prefill = 0;  // prefill tokens it still brings; 0 = decoding
  };
  std::unordered_map<TrajId, Turn> turns_;  // sessions leased to a GPU
  std::vector<std::unique_ptr<HostTier>> hosts_;  // one per arena
  std::unique_ptr<store::DiskBackend> disk_;
  std::vector<std::unique_ptr<PooledKv>> devices_;  // one per GPU
  std::unique_ptr<std::atomic<uint32_t>[]> gpu_client_;  // GPU -> engine attached to it (UINT32_MAX: none)
  std::mutex notes_mu_;  // the notes ring takes one producer: restore threads and the serve thread share it
  std::vector<std::unique_ptr<Mover>> movers_;      // two per GPU (down, up)
  std::vector<std::unique_ptr<Pipeline>> pipelines_;  // one per GPU
  std::vector<std::unique_ptr<Segment>> channels_;  // one per client
  std::vector<bool> dead_;                          // per client
  std::vector<uint64_t> died_ms_;                   // per client: when it was found dead
  uint64_t started_ms_ = 0;
  std::string warnings_;  // from the startup checks
  std::atomic<bool> stop_{false};
  std::thread thread_;
    };
}

