/**
 * @file Logging.hpp
 * @brief Thread-safe global log level and formatted messages to stdout/stderr.
 */
#pragma once

#include <string>
#include <string_view>

namespace calib::core {

enum class LogLevel {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
};

void setLogLevel(LogLevel level);
LogLevel getLogLevel();
bool shouldLog(LogLevel level);
/** Accepts e.g. "info", "debug", "warn"/"warning". */
bool parseLogLevel(const std::string &text, LogLevel &outLevel);
const char *toString(LogLevel level);
void log(LogLevel level, std::string_view message);

} // namespace calib::core
