#pragma once 
#include <string>  
#include <string_view> 
#include <utility>  

namespace sunlight {
    enum class StatusCode: int {  
        kOk = 0,  
        kInvalidArgument,  
        kNotFound, 
        kAlreadyExists,  
        kBusy,  
        kResourceExhausted,  
        kTransportError,  
        kInternal,  
    };  

    class Status {  
        public:  
          Status() = default;  
          Status(StatusCode code, std::string msg) : code_(code), msg_(std::move(msg)) {} 
          
          static Status OK() {return {}; }  
          static Status InvalidArgument(std::string m) {return {StatusCode::kInvalidArgument, std::move(m)}; }
          static Status NotFound(std::string m) {return {StatusCode::kNotFound, std::move(m)}; }  
          static Status AlreadyExists(std::string m) {return {StatusCode::kAlreadyExists, std::move(m)}; } 
          static Status Busy(std::string m) { return {StatusCode::kBusy, std::move(m)}; }
          static Status ResourceExhausted(std::string m) { return {StatusCode::kResourceExhausted, std::move(m)}; }
          static Status TransportError(std::string m) { return {StatusCode::kTransportError, std::move(m)}; }
          static Status Internal(std::string m) { return {StatusCode::kInternal, std::move(m)}; } 

          bool ok() const {return code_ == StatusCode::kOk; }
          StatusCode code() const {return code_; } 
          const std::string& message() const {return msg_; }  
          std::string ToString() const;  
          
          private: 
          StatusCode code_ = StatusCode::kOk;  
          std::string msg_;  
    };  
    std::string_view StatusCodeName(StatusCode code);  
}