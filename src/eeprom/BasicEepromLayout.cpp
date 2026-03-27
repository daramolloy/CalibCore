/**
 * @file BasicEepromLayout.cpp
 * @brief Minimal placeholder encoding (header + converged flag); extend for production devices.
 */
#include "calib/eeprom/BasicEepromLayout.hpp"

namespace calib::eeprom {

const char *BasicEepromLayout::id() const {
    return "basic_v1";
}

std::uint32_t BasicEepromLayout::version() const {
    return 1U;
}

std::vector<std::uint8_t> BasicEepromLayout::encode(const core::CalibrationResult &result) const {
    // Minimal placeholder: stable header + converged flag.
    std::vector<std::uint8_t> out{};
    out.push_back('U');
    out.push_back('C');
    out.push_back('C');
    out.push_back(static_cast<std::uint8_t>(version()));
    out.push_back(result.converged ? 1U : 0U);
    return out;
}

std::optional<core::CalibrationResult>
BasicEepromLayout::decode(const std::vector<std::uint8_t> &data) const {
    if (data.size() < 5 || data[0] != 'U' || data[1] != 'C' || data[2] != 'C') {
        return std::nullopt;
    }
    core::CalibrationResult result{};
    result.converged = (data[4] != 0U);
    result.solverSummary = "Decoded from basic EEPROM layout";
    return result;
}

core::EepromValidationReport
BasicEepromLayout::validate(const std::vector<std::uint8_t> &data) const {
    if (data.size() < 5) {
        return {.valid = false, .reason = "Data too small"};
    }
    if (data[0] != 'U' || data[1] != 'C' || data[2] != 'C') {
        return {.valid = false, .reason = "Invalid header"};
    }
    return {.valid = true, .reason = "ok"};
}

} // namespace calib::eeprom
