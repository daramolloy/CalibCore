/**
 * @file Crc32.cpp
 *
 * CRC-32 / ISO HDLC / Ethernet polynomial 0x04C11DB7 (reflected 0xEDB88320).
 */
#include "calib/eeprom/Crc32.hpp"

namespace calib::eeprom {

std::uint32_t crc32(const std::uint8_t *data, std::size_t len) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<std::uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = -(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

} // namespace calib::eeprom
