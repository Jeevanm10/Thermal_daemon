#include "InferenceScheduler.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
constexpr size_t kInputSize = 3 * 224 * 224;

bool isFloat32(const MNN::Tensor* tensor) {
    const halide_type_t type = tensor->getType();
    return type.code == halide_type_float && type.bits == 32;
}
}

InferenceScheduler::InferenceScheduler(const std::string& modelPath)
    : interpreter_(MNN::Interpreter::createFromFile(modelPath.c_str())) {
    if (!interpreter_) {
        throw std::runtime_error("could not load MNN model: " + modelPath);
    }
    try {
        if (initializeSession(ExecutionBackend::OPENCL_GPU)) {
            return;
        }
    } catch (...) {
        MNN::Interpreter::destroy(interpreter_);
        interpreter_ = nullptr;
        throw;
    }
    MNN::Interpreter::destroy(interpreter_);
    interpreter_ = nullptr;
    throw std::runtime_error(
        "MNN OpenCL GPU session could not be created; refusing to start "
        "on CPU");
}

InferenceScheduler::~InferenceScheduler() {
    if (interpreter_) {
        if (session_) {
            interpreter_->releaseSession(session_);
        }
        MNN::Interpreter::destroy(interpreter_);
    }
}

bool InferenceScheduler::initializeSession(ExecutionBackend backend) {
    MNN::ScheduleConfig config;
    config.type = backend == ExecutionBackend::OPENCL_GPU
                      ? MNN_FORWARD_OPENCL
                      : MNN_FORWARD_CPU;
    config.backupType = backend == ExecutionBackend::OPENCL_GPU
                            ? MNN_FORWARD_OPENCL
                            : MNN_FORWARD_CPU;
    config.numThread = backend == ExecutionBackend::CPU_FALLBACK ? 4 : 1;

    MNN::Session* nextSession = interpreter_->createSession(config);
    if (!nextSession) {
        std::cerr << "[Scheduler Warning] MNN could not create the "
                  << (backend == ExecutionBackend::OPENCL_GPU ? "OpenCL GPU"
                                                              : "CPU")
                  << " session.\n";
        return false;
    }

    int activeBackend = -1;
    if (!interpreter_->getSessionInfo(nextSession, MNN::Interpreter::BACKENDS,
                                      &activeBackend) ||
        activeBackend != config.type) {
        interpreter_->releaseSession(nextSession);
        std::cerr << "[Scheduler Warning] MNN did not select the requested "
                  << (backend == ExecutionBackend::OPENCL_GPU ? "OpenCL"
                                                              : "CPU")
                  << " primary backend.\n";
        return false;
    }

    MNN::Tensor* inputTensor = interpreter_->getSessionInput(nextSession, nullptr);
    MNN::Tensor* outputTensor =
        interpreter_->getSessionOutput(nextSession, nullptr);
    if (!inputTensor || !outputTensor || !isFloat32(inputTensor) ||
        !isFloat32(outputTensor) || inputTensor->dimensions() != 4) {
        interpreter_->releaseSession(nextSession);
        throw std::runtime_error(
            "MNN model must have float32 input and output and a supported "
            "four-dimensional input");
    }

    const std::vector<int> dims = inputTensor->shape();
    const bool isNhwc = dims.size() == 4 && dims[0] == 1 && dims[1] == 224 &&
                        dims[2] == 224 && dims[3] == 3;
    const bool isNchw = dims.size() == 4 && dims[0] == 1 && dims[1] == 3 &&
                        dims[2] == 224 && dims[3] == 224;
    if (!isNhwc && !isNchw) {
        interpreter_->releaseSession(nextSession);
        throw std::runtime_error(
            "MNN model input shape must be [1,224,224,3] or [1,3,224,224]");
    }

    if (session_) {
        interpreter_->releaseSession(session_);
    }
    session_ = nextSession;
    inputIsNhwc_ = isNhwc;
    currentBackend_ = backend;

    std::cout << "[Scheduler] MNN "
              << (backend == ExecutionBackend::OPENCL_GPU
                      ? "OpenCL primary backend"
                      : "CPU backend")
              << " selected.\n";
    return true;
}

void InferenceScheduler::switchBackend(ExecutionBackend backend) {
    if (currentBackend_ == backend ||
        (backend == ExecutionBackend::OPENCL_GPU && gpuUnavailable_)) {
        return;
    }

    if (backend == ExecutionBackend::CPU_FALLBACK) {
        std::cout << "[Daemon] Thermal mitigation active: switching to CPU.\n";
    } else {
        std::cout << "[Daemon] Thermal recovery: restoring the OpenCL GPU.\n";
    }

    try {
        if (!initializeSession(backend)) {
            if (backend == ExecutionBackend::OPENCL_GPU) {
                gpuUnavailable_ = true;
            } else {
                throw std::runtime_error("MNN CPU session could not be created");
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[Scheduler Warning] Could not switch inference backend ("
                  << e.what() << "). Keeping the current session.\n";
        if (backend == ExecutionBackend::OPENCL_GPU) {
            gpuUnavailable_ = true;
        }
    }
}

double InferenceScheduler::runInference(const std::vector<float>& input,
                                        std::vector<float>& output) {
    if (!interpreter_ || !session_) {
        throw std::runtime_error("MNN inference session is not initialized");
    }
    if (input.size() != kInputSize) {
        throw std::runtime_error(
            "input tensor must contain exactly 150528 float values");
    }

    MNN::Tensor* inputTensor = interpreter_->getSessionInput(session_, nullptr);
    if (!inputTensor || !isFloat32(inputTensor)) {
        throw std::runtime_error(
            "MNN model input must be float32");
    }

    const auto start = std::chrono::steady_clock::now();
    const MNN::Tensor::DimensionType inputFormat =
        inputIsNhwc_ ? MNN::Tensor::TENSORFLOW : MNN::Tensor::CAFFE;
    MNN::Tensor hostInput(inputTensor, inputFormat);
    if (hostInput.elementSize() != static_cast<int>(kInputSize)) {
        throw std::runtime_error(
            "MNN model input must contain exactly 150528 float32 values");
    }
    float* modelInput = hostInput.host<float>();
    if (!modelInput) {
        throw std::runtime_error("could not allocate host input tensor");
    }
    if (inputIsNhwc_) {
        for (size_t pixel = 0; pixel < 224 * 224; ++pixel) {
            modelInput[pixel * 3] = input[pixel];
            modelInput[pixel * 3 + 1] = input[224 * 224 + pixel];
            modelInput[pixel * 3 + 2] = input[2 * 224 * 224 + pixel];
        }
    } else {
        std::copy(input.begin(), input.end(), modelInput);
    }

    if (currentBackend_ == ExecutionBackend::CPU_FALLBACK &&
        inputTensor->host<float>()) {
        std::copy(modelInput, modelInput + kInputSize,
                  inputTensor->host<float>());
    } else if (!inputTensor->copyFromHostTensor(&hostInput)) {
        throw std::runtime_error("could not copy input to the MNN backend");
    }

    if (interpreter_->runSession(session_) != MNN::NO_ERROR) {
        throw std::runtime_error("MNN inference failed");
    }

    MNN::Tensor* outputTensor =
        interpreter_->getSessionOutput(session_, nullptr);
    if (!outputTensor || !isFloat32(outputTensor) ||
        outputTensor->elementSize() <= 0) {
        throw std::runtime_error(
            "MNN model output must be a non-empty float32 tensor");
    }
    MNN::Tensor hostOutput(outputTensor, MNN::Tensor::CAFFE);
    float* hostOutputData = hostOutput.host<float>();
    if (!hostOutputData) {
        throw std::runtime_error("could not allocate host output tensor");
    }
    if (outputTensor->host<float>()) {
        std::copy(outputTensor->host<float>(),
                  outputTensor->host<float>() + outputTensor->elementSize(),
                  hostOutputData);
    } else if (!outputTensor->copyToHostTensor(&hostOutput)) {
        throw std::runtime_error("could not copy MNN output to host");
    }
    output.assign(hostOutputData, hostOutputData + hostOutput.elementSize());

    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}
