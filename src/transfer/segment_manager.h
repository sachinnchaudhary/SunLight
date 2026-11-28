#pragma once

#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "common/status.h"
#include "metadata/metadata_store.h"
#include "transfer/segment.h"
#include "transfer/types.h"

namespace sunlight::transfer {

std::string SegmentKey(const std::string& name);

class SegmentManager {
 public:
  SegmentManager(metadata::MetadataStore* store, LocalSegment* local)
      : store_(store), local_(local) {}

  SegmentManager(const SegmentManager&) = delete;
  SegmentManager& operator=(const SegmentManager&) = delete;

  Status PublishLocal();
 
  Status UnpublishLocal();

  Status OpenSegment(const std::string& name, SegmentID* id);
  Status CloseSegment(SegmentID id);

  std::shared_ptr<const SegmentDesc> GetSegment(SegmentID id) const;

  Status RefreshSegment(SegmentID id);

 private:
  Status Fetch(const std::string& name, std::shared_ptr<const SegmentDesc>* out);

  metadata::MetadataStore* store_;
  LocalSegment* local_;

  mutable std::shared_mutex mu_;  
  SegmentID next_id_ = 0;
  std::unordered_map<SegmentID, std::shared_ptr<const SegmentDesc>> by_id_;
  std::unordered_map<std::string, SegmentID> by_name_;
};

}  
