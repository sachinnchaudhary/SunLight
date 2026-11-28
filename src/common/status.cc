#include "common/status.h"  

namespace sunlight {
    std::string_view StatusCodeName(StatusCode code) {  
        switch (code) { 
            case StatusCode::kOk:    return "OK";  
            case StatusCode::kInvalidArgument:  return "InvalidArgument";  
            case StatusCode::kNotFound:          return "NotFound";
            case StatusCode::kAlreadyExists:     return "AlreadyExists";
            case StatusCode::kBusy:              return "Busy";
            case StatusCode::kResourceExhausted: return "ResourceExhausted";
            case StatusCode::kTransportError:    return "TransportError";
            case StatusCode::kInternal:          return "Internal";
        }
        return "Unknown";  
    }
    std::string Status::ToString() const {  
        std::string s(StatusCodeName(code_));  
        if (!msg_.empty()) {  
            s += ": ";  
            s += msg_;  
        }
        return s;  
    }
}