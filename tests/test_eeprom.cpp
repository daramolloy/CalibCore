/**
 * @file test_eeprom.cpp
 * @brief Validates @c BasicEepromLayout encode/decode/validate and error paths.
 */
#include <cassert>
#include <cmath>
#include <vector>

#include "calib/eeprom/BasicEepromLayout.hpp"
#include "calib/eeprom/Crc32.hpp"
#include "calib/eeprom/PackedIntrinsicEepromLayout.hpp"

int main() {
    calib::eeprom::BasicEepromLayout layout{};
    assert(std::string(layout.id()) == "basic_v1");
    assert(layout.version() == 1U);

    calib::core::CalibrationResult input{};
    input.converged = true;
    const auto data = layout.encode(input);
    assert(data.size() == 5U);
    assert(data[0] == 'U');
    assert(data[1] == 'C');
    assert(data[2] == 'C');
    assert(data[3] == 1U);
    assert(data[4] == 1U);

    const auto decoded = layout.decode(data);
    assert(decoded.has_value());
    assert(decoded->converged);
    assert(decoded->solverSummary == "Decoded from basic EEPROM layout");

    auto report = layout.validate(data);
    assert(report.valid);
    assert(report.reason == "ok");

    const std::vector<std::uint8_t> tooSmall{1, 2, 3};
    const auto decodedSmall = layout.decode(tooSmall);
    assert(!decodedSmall.has_value());
    report = layout.validate(tooSmall);
    assert(!report.valid);
    assert(report.reason == "Data too small");

    const std::vector<std::uint8_t> badHeader{'X', 'Y', 'Z', 1, 0};
    const auto decodedHeader = layout.decode(badHeader);
    assert(!decodedHeader.has_value());
    report = layout.validate(badHeader);
    assert(!report.valid);
    assert(report.reason == "Invalid header");

    // CRC-32 test vector (ISO HDLC)
    const unsigned char testMsg[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    assert(calib::eeprom::crc32(testMsg, sizeof(testMsg)) == 0xCBF43926U);

    calib::eeprom::PackedIntrinsicEepromLayout packed{};
    assert(std::string(packed.id()) == "intrinsic_crc32_v1");
    assert(packed.version() == 2U);

    calib::core::CalibrationResult packedIn{};
    packedIn.converged = true;
    packedIn.parameters.cameraModelId = "pinhole_radtan_dual";
    packedIn.parameters.intrinsics = {800.0, 810.0, 320.0, 240.0, 0.01};
    packedIn.parameters.forwardDistortion.coefficients = {0.1, -0.05, 0.0, 0.0, 0.0};

    const auto blob = packed.encode(packedIn);
    assert(!blob.empty());
    auto vr = packed.validate(blob);
    assert(vr.valid);
    const auto packedOut = packed.decode(blob);
    assert(packedOut.has_value());
    assert(packedOut->converged);
    assert(packedOut->parameters.cameraModelId == "pinhole_radtan_dual");
    assert(std::abs(packedOut->parameters.intrinsics.fx - 800.0) < 1e-9);

    std::vector<std::uint8_t> tampered = blob;
    tampered[tampered.size() / 2] ^= 0xFFU;
    assert(!packed.decode(tampered).has_value());

    return 0;
}
