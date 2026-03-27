/**
 * @file PackedIntrinsicEepromLayout.cpp
 *
 * Wire format (little-endian):
 *   [0:4)   magic "UIC1"
 *   [4:8)   uint32 layout_version (1)
 *   [8:12)  uint32 flags (bit0 = converged)
 *   [12:16) uint32 camera_model_id_byte_length
 *   [...]   UTF-8 camera_model_id
 *   align4  zero padding to 4-byte boundary
 *   uint32  n_intrinsic (must be 5)
 *   5× float64 fx, fy, cx, cy, skew
 *   uint32  n_forward
 *   n_forward × float64 coefficients
 *   uint32  crc32 over [0 .. crc_field_start)
 */
#include "calib/eeprom/PackedIntrinsicEepromLayout.hpp"

#include <cstring>
#include <limits>
#include <string>

#include "calib/eeprom/Crc32.hpp"

namespace calib::eeprom {
namespace {

constexpr std::uint32_t kLayoutVersion = 1U;
constexpr std::uint32_t kMagic0 =
    static_cast<std::uint32_t>('U') | (static_cast<std::uint32_t>('I') << 8) |
    (static_cast<std::uint32_t>('C') << 16) | (static_cast<std::uint32_t>('1') << 24);

void appendU32LE(std::vector<std::uint8_t> &out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
}

void appendF64LE(std::vector<std::uint8_t> &out, double d) {
    static_assert(sizeof(double) == 8U);
    std::uint64_t u{};
    std::memcpy(&u, &d, sizeof(double));
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((u >> (8 * i)) & 0xFFU));
    }
}

bool readU32LE(const std::uint8_t *p, std::size_t len, std::size_t off, std::uint32_t &out) {
    if (off + 4U > len) {
        return false;
    }
    out = static_cast<std::uint32_t>(p[off]) | (static_cast<std::uint32_t>(p[off + 1]) << 8) |
          (static_cast<std::uint32_t>(p[off + 2]) << 16) |
          (static_cast<std::uint32_t>(p[off + 3]) << 24);
    return true;
}

bool readF64LE(const std::uint8_t *p, std::size_t len, std::size_t off, double &out) {
    if (off + 8U > len) {
        return false;
    }
    std::uint64_t u = 0;
    for (int i = 0; i < 8; ++i) {
        u |= static_cast<std::uint64_t>(p[off + static_cast<std::size_t>(i)]) << (8 * i);
    }
    std::memcpy(&out, &u, sizeof(double));
    return true;
}

std::size_t align4(std::size_t n) {
    return (n + 3U) & ~static_cast<std::size_t>(3U);
}

} // namespace

const char *PackedIntrinsicEepromLayout::id() const {
    return "intrinsic_crc32_v1";
}

std::uint32_t PackedIntrinsicEepromLayout::version() const {
    return 2U;
}

std::vector<std::uint8_t>
PackedIntrinsicEepromLayout::encode(const core::CalibrationResult &result) const {
    std::vector<std::uint8_t> out{};
    const std::string mid = result.parameters.cameraModelId;
    if (mid.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        return out;
    }
    const auto modelLen = static_cast<std::uint32_t>(mid.size());

    appendU32LE(out, kMagic0);
    appendU32LE(out, kLayoutVersion);
    appendU32LE(out, result.converged ? 1U : 0U);
    appendU32LE(out, modelLen);
    for (char c : mid) {
        out.push_back(static_cast<std::uint8_t>(c));
    }
    while ((out.size() & 3U) != 0U) {
        out.push_back(0U);
    }

    appendU32LE(out, 5U);
    appendF64LE(out, result.parameters.intrinsics.fx);
    appendF64LE(out, result.parameters.intrinsics.fy);
    appendF64LE(out, result.parameters.intrinsics.cx);
    appendF64LE(out, result.parameters.intrinsics.cy);
    appendF64LE(out, result.parameters.intrinsics.skew);

    const auto &fwd = result.parameters.forwardDistortion.coefficients;
    const std::uint32_t nf = static_cast<std::uint32_t>(
        std::min<std::size_t>(fwd.size(), static_cast<std::size_t>(256U)));
    appendU32LE(out, nf);
    for (std::uint32_t i = 0; i < nf; ++i) {
        appendF64LE(out, fwd[static_cast<std::size_t>(i)]);
    }

    const std::size_t crcOff = out.size();
    const std::uint32_t crc = crc32(out.data(), crcOff);
    appendU32LE(out, crc);
    return out;
}

std::optional<core::CalibrationResult>
PackedIntrinsicEepromLayout::decode(const std::vector<std::uint8_t> &data) const {
    if (data.size() < 20U) {
        return std::nullopt;
    }
    std::uint32_t magic = 0;
    if (!readU32LE(data.data(), data.size(), 0, magic) || magic != kMagic0) {
        return std::nullopt;
    }
    std::uint32_t lv = 0;
    if (!readU32LE(data.data(), data.size(), 4, lv) || lv != kLayoutVersion) {
        return std::nullopt;
    }
    std::uint32_t storedCrc = 0;
    if (data.size() < 4U) {
        return std::nullopt;
    }
    if (!readU32LE(data.data(), data.size(), data.size() - 4U, storedCrc)) {
        return std::nullopt;
    }
    const std::uint32_t computed = crc32(data.data(), data.size() - 4U);
    if (computed != storedCrc) {
        return std::nullopt;
    }

    std::uint32_t flags = 0;
    readU32LE(data.data(), data.size(), 8, flags);
    std::uint32_t modelLen = 0;
    readU32LE(data.data(), data.size(), 12, modelLen);
    if (data.size() < 16U + static_cast<std::size_t>(modelLen)) {
        return std::nullopt;
    }
    std::string modelId{};
    modelId.reserve(modelLen);
    for (std::uint32_t i = 0; i < modelLen; ++i) {
        modelId.push_back(static_cast<char>(data[16U + static_cast<std::size_t>(i)]));
    }
    std::size_t pos = align4(16U + static_cast<std::size_t>(modelLen)); // skip model id + pad
    std::uint32_t nInt = 0;
    if (!readU32LE(data.data(), data.size(), pos, nInt) || nInt != 5U) {
        return std::nullopt;
    }
    pos += 4U;
    core::CalibrationResult r{};
    r.converged = (flags & 1U) != 0U;
    r.parameters.cameraModelId = modelId;
    if (!readF64LE(data.data(), data.size(), pos, r.parameters.intrinsics.fx)) {
        return std::nullopt;
    }
    pos += 8U;
    if (!readF64LE(data.data(), data.size(), pos, r.parameters.intrinsics.fy)) {
        return std::nullopt;
    }
    pos += 8U;
    if (!readF64LE(data.data(), data.size(), pos, r.parameters.intrinsics.cx)) {
        return std::nullopt;
    }
    pos += 8U;
    if (!readF64LE(data.data(), data.size(), pos, r.parameters.intrinsics.cy)) {
        return std::nullopt;
    }
    pos += 8U;
    if (!readF64LE(data.data(), data.size(), pos, r.parameters.intrinsics.skew)) {
        return std::nullopt;
    }
    pos += 8U;
    std::uint32_t nf = 0;
    if (!readU32LE(data.data(), data.size(), pos, nf)) {
        return std::nullopt;
    }
    pos += 4U;
    r.parameters.forwardDistortion.name = modelId + "_forward";
    r.parameters.forwardDistortion.coefficients.clear();
    r.parameters.forwardDistortion.coefficients.reserve(nf);
    for (std::uint32_t i = 0; i < nf; ++i) {
        double c = 0.0;
        if (!readF64LE(data.data(), data.size(), pos, c)) {
            return std::nullopt;
        }
        pos += 8U;
        r.parameters.forwardDistortion.coefficients.push_back(c);
    }
    if (pos + 4U != data.size()) {
        return std::nullopt;
    }
    r.solverSummary = "Decoded from intrinsic_crc32_v1 EEPROM layout";
    return r;
}

core::EepromValidationReport
PackedIntrinsicEepromLayout::validate(const std::vector<std::uint8_t> &data) const {
    if (data.size() < 20U) {
        return {.valid = false, .reason = "Data too small"};
    }
    std::uint32_t magic = 0;
    if (!readU32LE(data.data(), data.size(), 0, magic) || magic != kMagic0) {
        return {.valid = false, .reason = "Invalid magic"};
    }
    std::uint32_t lv = 0;
    if (!readU32LE(data.data(), data.size(), 4, lv) || lv != kLayoutVersion) {
        return {.valid = false, .reason = "Unsupported layout_version"};
    }
    if (data.size() < 8U) {
        return {.valid = false, .reason = "Data too small for CRC"};
    }
    std::uint32_t storedCrc = 0;
    readU32LE(data.data(), data.size(), data.size() - 4U, storedCrc);
    const std::uint32_t computed = crc32(data.data(), data.size() - 4U);
    if (computed != storedCrc) {
        return {.valid = false, .reason = "CRC mismatch"};
    }
    return {.valid = true, .reason = "ok"};
}

} // namespace calib::eeprom
