#pragma once

#include <MNN/Interpreter.hpp>

#include <string>
#include <vector>

enum class ExecutionBackend {
    OPENCL_GPU,
    CPU_FALLBACK
};

class InferenceScheduler {
public:
    explicit InferenceScheduler(const std::string& modelPath);
    ~InferenceScheduler();

    InferenceScheduler(const InferenceScheduler&) = delete;
    InferenceScheduler& operator=(const InferenceScheduler&) = delete;

    void switchBackend(ExecutionBackend backend);
    double runInference(const std::vector<float>& input,
                        std::vector<float>& output);
    ExecutionBackend currentBackend() const { return currentBackend_; }

private:
    bool initializeSession(ExecutionBackend backend);

    MNN::Interpreter* interpreter_ = nullptr;
    MNN::Session* session_ = nullptr;
    ExecutionBackend currentBackend_ = ExecutionBackend::CPU_FALLBACK;
    bool gpuUnavailable_ = false;
    bool inputIsNhwc_ = false;
};
