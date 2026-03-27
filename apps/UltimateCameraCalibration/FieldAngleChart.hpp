/**
 * @file FieldAngleChart.hpp
 * @brief Shared layout/drawing for field-angle diagnostic charts (OpenCV).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

#include <opencv2/imgproc.hpp>

namespace calib::app::chart {

/** Margins around the plot area (pixels). */
struct ChartMargins {
    int left{88};
    int right{48};
    int top{58};
    int bottom{76};
};

inline int yTickLabelPrecision(double yMax) {
    if (!std::isfinite(yMax) || yMax <= 0.0) {
        return 3;
    }
    if (yMax < 0.0001) {
        return 6;
    }
    if (yMax < 0.01) {
        return 5;
    }
    if (yMax < 1.0) {
        return 4;
    }
    if (yMax < 100.0) {
        return 2;
    }
    return 1;
}

/** Width needed for Y tick labels (OpenCV Hershey simplex). */
inline int measureLeftMarginForYTicks(double yMax, int numDivisions, double fontScale,
                                      int thickness) {
    int baseline = 0;
    int maxW = 0;
    const int prec = yTickLabelPrecision(yMax);
    for (int i = 0; i <= numDivisions; ++i) {
        const double yv = yMax * static_cast<double>(i) / static_cast<double>(numDivisions);
        std::ostringstream os;
        os << std::fixed << std::setprecision(prec) << yv;
        const cv::Size sz =
            cv::getTextSize(os.str(), cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
        maxW = std::max(maxW, sz.width);
    }
    return std::clamp(maxW + 22, 64, 160);
}

inline void fillChartBackground(cv::Mat &img) {
    img.setTo(cv::Scalar(248, 246, 244));
}

/** Main title centered over the full canvas width. */
inline void drawMainTitle(cv::Mat &img, const std::string &title, int yBaseline, double fontScale,
                          const cv::Scalar &color, int thickness) {
    int baseline = 0;
    const cv::Size sz =
        cv::getTextSize(title, cv::FONT_HERSHEY_DUPLEX, fontScale, thickness, &baseline);
    const int x = (img.cols - sz.width) / 2;
    cv::putText(img, title, cv::Point(x, yBaseline), cv::FONT_HERSHEY_DUPLEX, fontScale, color,
                thickness, cv::LINE_AA);
}

/** Small subtitle (e.g. Y quantity) under the title, left-aligned under title area. */
inline void drawSubtitle(cv::Mat &img, const std::string &text, int x, int yBaseline,
                         double fontScale, const cv::Scalar &color) {
    cv::putText(img, text, cv::Point(x, yBaseline), cv::FONT_HERSHEY_SIMPLEX, fontScale, color, 1,
                cv::LINE_AA);
}

/** Plot frame: white interior, subtle border. */
inline void drawPlotFrame(cv::Mat &img, const cv::Rect &plotRect) {
    cv::rectangle(img, plotRect, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
    cv::rectangle(img, plotRect, cv::Scalar(72, 72, 78), 1, cv::LINE_AA);
}

inline cv::Scalar gridLineColor() {
    return cv::Scalar(232, 230, 228);
}

inline cv::Scalar minorTextColor() {
    return cv::Scalar(58, 58, 62);
}

/** X-axis caption centered under the plot (e.g. "Field angle (deg)"). */
inline void drawCenteredXAxisCaption(cv::Mat &img, const std::string &text,
                                     const cv::Rect &plotRect, int yBelowPlotBaseline,
                                     double fontScale, const cv::Scalar &color) {
    int baseline = 0;
    const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
    const int cx = plotRect.x + plotRect.width / 2;
    cv::putText(img, text, cv::Point(cx - sz.width / 2, yBelowPlotBaseline),
                cv::FONT_HERSHEY_SIMPLEX, fontScale, color, 1, cv::LINE_AA);
}

inline void drawLegendRow(cv::Mat &img, int x, int baselineY, const cv::Scalar &color,
                          const std::string &text) {
    const int sq = 11;
    const int top = baselineY - sq + 2;
    cv::rectangle(img, cv::Rect(x, top, sq, sq), color, -1, cv::LINE_AA);
    cv::rectangle(img, cv::Rect(x, top, sq, sq), cv::Scalar(240, 240, 245), 1, cv::LINE_AA);
    cv::putText(img, text, cv::Point(x + sq + 8, baselineY), cv::FONT_HERSHEY_SIMPLEX, 0.46,
                minorTextColor(), 1, cv::LINE_AA);
}

} // namespace calib::app::chart
