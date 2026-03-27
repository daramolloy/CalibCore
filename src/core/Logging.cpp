/**
 * @file Logging.cpp
 * @brief Global log level (mutex-protected) and stderr for Error level.
 */
#include "calib/core/Logging.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <mutex>

namespace calib::core {

namespace {

std::mutex gLogMutex{};
LogLevel gLevel = LogLevel::Info;

std::string lowerCopy(const std::string &text) {
    std::string out = text;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

} // namespace

void setLogLevel(LogLevel level) {
    std::lock_guard<std::mutex> lock(gLogMutex);
    gLevel = level;
}

LogLevel getLogLevel() {
    std::lock_guard<std::mutex> lock(gLogMutex);
    return gLevel;
}

bool shouldLog(LogLevel level) {
    return static_cast<int>(level) <= static_cast<int>(getLogLevel());
}

bool parseLogLevel(const std::string &text, LogLevel &outLevel) {
    const auto t = lowerCopy(text);
    if (t == "error") {
        outLevel = LogLevel::Error;
        return true;
    }
    if (t == "warn" || t == "warning") {
        outLevel = LogLevel::Warn;
        return true;
    }
    if (t == "info") {
        outLevel = LogLevel::Info;
        return true;
    }
    if (t == "debug") {
        outLevel = LogLevel::Debug;
        return true;
    }
    if (t == "trace") {
        outLevel = LogLevel::Trace;
        return true;
    }
    return false;
}

const char *toString(LogLevel level) {
    switch (level) {
    case LogLevel::Error:
        return "ERROR";
    case LogLevel::Warn:
        return "WARN";
    case LogLevel::Info:
        return "INFO";
    case LogLevel::Debug:
        return "DEBUG";
    case LogLevel::Trace:
        return "TRACE";
    default:
        return "UNKNOWN";
    }
}

void log(LogLevel level, std::string_view message) {
    if (!shouldLog(level)) {
        return;
    }
    std::lock_guard<std::mutex> lock(gLogMutex);
    std::ostream &os = (level == LogLevel::Error) ? std::cerr : std::cout;
    os << "[" << toString(level) << "] " << message << "\n";
}

} // namespace calib::core
