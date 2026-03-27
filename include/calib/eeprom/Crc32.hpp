/**
 * @file Crc32.hpp
 * @brief IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320), little-endian wire format.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace calib::eeprom {

/** Full 32-bit CRC over @p data (same as Ethernet / ZIP / PNG). */
std::uint32_t crc32(const std::uint8_t *data, std::size_t len);

inline std::uint32_t crc32(const std::vector<std::uint8_t> &data) {
    return crc32(data.data(), data.size());
}

} // namespace calib::eeprom
