/**
 * @file IEepromLayout.hpp
 * @brief Serialize calibration results to a binary layout for embedded storage.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "calib/core/Types.hpp"

namespace calib::core {

struct EepromValidationReport {
    bool valid{false};
    std::string reason{};
};

/** Versioned on-device encoding of @ref CalibrationResult. */
class IEepromLayout {
  public:
    virtual ~IEepromLayout() = default;
    virtual const char *id() const = 0;
    virtual std::uint32_t version() const = 0;

    virtual std::vector<std::uint8_t> encode(const CalibrationResult &result) const = 0;
    virtual std::optional<CalibrationResult>
    decode(const std::vector<std::uint8_t> &data) const = 0;
    virtual EepromValidationReport validate(const std::vector<std::uint8_t> &data) const = 0;
};

} // namespace calib::core
