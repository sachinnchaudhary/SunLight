#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/status.h"
#include "store/types.h"

namespace sunlight::store {

// What a Store client needs from the Master. Implemented by MasterService
// (in-process) and MasterClient (over the network), so client code can use
// either one unchanged.
class MasterApi {
 public:
  virtual ~MasterApi() = default;

  virtual Status MountSegment(const std::string& name, uint64_t base, uint64_t size) = 0;
  virtual Status UnmountSegment(const std::string& name) = 0;
  // "I'm alive." NotFound = the Master dropped (or never had) this segment:
  // the client should MountSegment again.
  virtual Status Heartbeat(const std::string& name) = 0;

  virtual Status PutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                          std::vector<ReplicaDesc>* replicas) = 0;
  virtual Status PutEnd(const ObjectKey& key) = 0;
  virtual Status PutRevoke(const ObjectKey& key) = 0;
  virtual Status GetReplicaList(const ObjectKey& key, std::vector<ReplicaDesc>* replicas) = 0;
  virtual bool Exist(const ObjectKey& key) = 0;  // false also if the Master is unreachable
  virtual Status Remove(const ObjectKey& key, bool force = false) = 0;

  virtual Status DiskHeartbeat(const std::string& owner, size_t max_tasks, DiskTasks* tasks) = 0;

  virtual Status NotifyOffloaded(const std::string& owner, const std::vector<ObjectKey>& keys,
                                 const std::vector<uint64_t>& sizes, bool recovery) = 0;

  virtual Status DiskEvicted(const std::string& owner, const std::vector<ObjectKey>& keys) = 0;
};

}  // namespace sunlight::store
