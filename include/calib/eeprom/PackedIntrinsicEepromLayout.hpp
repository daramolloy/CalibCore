/**
 * @file PackedIntrinsicEepromLayout.hpp
 * @brief Packed intrinsics + forward distortion + CRC-32 (little-endian) for production use.
 */
#pragma once

#include "calib/core/interfaces/IEepromLayout.hpp"

namespace calib::eeprom {

class PackedIntrinsicEepromLayout final : public core::IEepromLayout {
  public:
    const char *id() const override;
    std::uint32_t version() const override;
    std::vector<std::uint8_t> encode(const core::CalibrationResult &result) const override;
    std::optional<core::CalibrationResult>
    decode(const std::vector<std::uint8_t> &data) const override;
    core::EepromValidationReport validate(const std::vector<std::uint8_t> &data) const override;
};

} // namespace calib::eeprom
