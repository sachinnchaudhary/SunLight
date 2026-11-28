#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace sunlight::transfer {

using SegmentID = uint64_t;
inline constexpr SegmentID kInvalidSegmentID = std::numeric_limits<SegmentID>::max();

using BatchID = uint64_t;
inline constexpr BatchID kInvalidBatchID = std::numeric_limits<BatchID>::max();

enum class OpCode : uint8_t {
  kRead,   
  kWrite,  
};

struct TransferRequest {
  OpCode opcode = OpCode::kWrite;
  void* source = nullptr;                  
  SegmentID target_id = kInvalidSegmentID; 
  uint64_t target_offset = 0;               
  size_t length = 0;                      
};

enum class TransferState : uint8_t {
  kWaiting,    
  kCompleted,  
  kFailed,     
  kInvalid,  
};

struct TransferStatus {
  TransferState state = TransferState::kInvalid;
  size_t transferred_bytes = 0;  
};

}  
