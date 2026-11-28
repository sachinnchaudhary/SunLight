#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common/status.h"
#include "store/master/master_api.h"
#include "store/master/master_service.h"  // MasterService::Stats

namespace sunlight::store {

namespace rpc {
class RpcClient;
}

// The Master, seen from another process: same API as MasterService, every
// call is one RPC. Thread-safe (calls are serialized on one connection).
class MasterClient final : public MasterApi {
 public:
  explicit MasterClient(const std::string& endpoint, int timeout_ms = 5000);
  ~MasterClient() override;
  MasterClient(const MasterClient&) = delete;
  MasterClient& operator=(const MasterClient&) = delete;

  Status Ping();

  Status MountSegment(const std::string& name, uint64_t base, uint64_t size) override;
  Status UnmountSegment(const std::string& name) override;
  Status Heartbeat(const std::string& name) override;
  Status PutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                  std::vector<ReplicaDesc>* replicas) override;
  Status PutEnd(const ObjectKey& key) override;
  Status PutRevoke(const ObjectKey& key) override;
  Status GetReplicaList(const ObjectKey& key, std::vector<ReplicaDesc>* replicas) override;
  bool Exist(const ObjectKey& key) override;
  Status Remove(const ObjectKey& key, bool force = false) override;

  Status DiskHeartbeat(const std::string& owner, size_t max_tasks, DiskTasks* tasks) override;
  Status NotifyOffloaded(const std::string& owner, const std::vector<ObjectKey>& keys,
                         const std::vector<uint64_t>& sizes, bool recovery) override;
  Status DiskEvicted(const std::string& owner, const std::vector<ObjectKey>& keys) override;

  Status RemoveAll(size_t* removed);
  Status GetStats(MasterService::Stats* stats);

 private:
  std::unique_ptr<rpc::RpcClient> rpc_;
};

}  // namespace sunlight::store
