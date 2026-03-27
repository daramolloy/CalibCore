/**
 * @file generate_checkerboard_fixtures.cpp
 * @brief Integration-test helper: writes synthetic chessboard PNGs (inner corners cols×rows) with
 * margin and mild warp.
 */
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "Usage: generate_checkerboard_fixtures <out_dir> <count> [inner_cols] "
                     "[inner_rows]\n";
        return 2;
    }
    const std::filesystem::path outDir = argv[1];
    const int count = std::stoi(argv[2]);
    const int innerCols = argc > 3 ? std::stoi(argv[3]) : 9;
    const int innerRows = argc > 4 ? std::stoi(argv[4]) : 6;
    if (count < 10) {
        std::cerr << "count must be >= 10 (checkerboard quality gate)\n";
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    if (ec) {
        std::cerr << "Failed to create directory: " << outDir << "\n";
        return 1;
    }

    const int squarePx = 55;
    const int squaresX = innerCols + 1;
    const int squaresY = innerRows + 1;
    const int bh = squaresY * squarePx;
    const int bw = squaresX * squarePx;
    cv::Mat coreBoard(bh, bw, CV_8UC1, cv::Scalar(255));
    for (int i = 0; i < squaresY; ++i) {
        for (int j = 0; j < squaresX; ++j) {
            if (((i + j) & 1) == 0) {
                coreBoard(cv::Rect(j * squarePx, i * squarePx, squarePx, squarePx)).setTo(0);
            }
        }
    }

    // Extra white border helps findChessboardCorners(SB) on synthetic views.
    const int margin = 120;
    const int h = bh + 2 * margin;
    const int w = bw + 2 * margin;
    cv::Mat board(h, w, CV_8UC1, cv::Scalar(255));
    coreBoard.copyTo(board(cv::Rect(margin, margin, bw, bh)));

    const cv::Point2f center(static_cast<float>(w) * 0.5F, static_cast<float>(h) * 0.5F);
    for (int i = 0; i < count; ++i) {
        cv::Mat color;
        cv::cvtColor(board, color, cv::COLOR_GRAY2BGR);
        // Subtle transforms only synthetic chessboards are brittle for SB.
        const double angle = static_cast<double>(i - count / 2) * 0.35;
        const double scale = 1.0 + static_cast<double>(i % 3) * 0.008;
        cv::Mat rot = cv::getRotationMatrix2D(center, angle, scale);
        rot.at<double>(0, 2) += static_cast<double>((i % 7) - 3) * 0.8;
        rot.at<double>(1, 2) += static_cast<double>(((i / 4) % 7) - 3) * 0.8;
        cv::Mat warped;
        cv::warpAffine(color, warped, rot, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                       cv::Scalar(255, 255, 255));
        cv::GaussianBlur(warped, warped, cv::Size(3, 3), 0);
        std::ostringstream name;
        name << "frame_" << std::setw(3) << std::setfill('0') << i << ".png";
        const auto path = outDir / name.str();
        if (!cv::imwrite(path.string(), warped)) {
            std::cerr << "imwrite failed: " << path << "\n";
            return 1;
        }
    }

    std::cout << "Wrote " << count << " images to " << outDir.string() << "\n";
    return 0;
}
