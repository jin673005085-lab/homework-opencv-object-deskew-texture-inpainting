#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using Quad = std::vector<cv::Point2f>;

static cv::Point2f centerOf(const Quad& quad) {
    return (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25f;
}

static double length(const cv::Point2f& point) {
    return std::hypot(point.x, point.y);
}

static cv::Mat readImage(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > std::numeric_limits<int>::max())
        throw std::runtime_error("Cannot read input file, or its size is unsupported.");
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size))
        throw std::runtime_error("Cannot read the complete input file.");
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Unsupported or damaged input image.");
    return image;
}

static void writePng(const fs::path& path, const cv::Mat& image) {
    auto extension = path.extension().string();
    for (char& c : extension) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (extension != ".png") throw std::runtime_error("Use a .png output filename.");
    std::vector<unsigned char> bytes;
    if (!cv::imencode(".png", image, bytes)) throw std::runtime_error("PNG encoding failed.");
#ifdef _WIN32
    auto* file = _wfopen(path.c_str(), L"wbx");
#else
    auto* file = std::fopen(path.c_str(), "wbx");
#endif
    if (!file) throw std::runtime_error("Cannot create output. Check the path and use a new filename.");
    const auto written = std::fwrite(bytes.data(), 1, bytes.size(), file);
    const int closed = std::fclose(file);
    if (written != bytes.size() || closed != 0) {
        std::error_code error;
        fs::remove(path, error);
        throw std::runtime_error(error ? "PNG write failed; the output may be incomplete."
                                       : "PNG write failed.");
    }
}

static cv::Rect insideBlackFrame(const cv::Mat& image) {
    // shortcut: ignore thin dark lines spanning the canvas, use explicit corners for irregular frames.
    cv::Rect inner(0, 0, image.cols, image.rows);
    for (int i = 0; i < image.rows / 50 && cv::norm(image.row(i), cv::NORM_INF) <= 32; ++i) {
        ++inner.y;
        --inner.height;
    }
    for (int i = 0; i < image.rows / 50 && cv::norm(image.row(image.rows - 1 - i), cv::NORM_INF) <= 32; ++i)
        --inner.height;
    for (int i = 0; i < image.cols / 50 && cv::norm(image.col(i), cv::NORM_INF) <= 32; ++i) {
        ++inner.x;
        --inner.width;
    }
    for (int i = 0; i < image.cols / 50 && cv::norm(image.col(image.cols - 1 - i), cv::NORM_INF) <= 32; ++i)
        --inner.width;
    return inner;
}

static Quad detectQuad(const cv::Mat& image) {
    cv::Mat preview = image;
    const double scale = std::min(1.0, 1400.0 / std::max(image.cols, image.rows));
    if (scale < 1) {
        const cv::Size size(std::max(1, cvRound(image.cols * scale)),
                            std::max(1, cvRound(image.rows * scale)));
        cv::resize(image, preview, size, 0, 0, cv::INTER_AREA);
    }
    cv::Mat blurred;
    cv::GaussianBlur(preview, blurred, {5, 5}, 1);
    const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {3, 3});
    double bestScore = 0;
    Quad best;

    // shortcut: a central quadrilateral with visible edges, use explicit corners for ambiguous scenes.
    struct DetectionPass { int threshold; bool useHull; bool useMedian = false; };
    const DetectionPass passes[] = {{25, false}, {55, false}, {0, false}, {25, true}, {20, true, true}};
    for (const auto [threshold, useHull, useMedian] : passes) {
        const bool whiteFallback = threshold == 0;
        if ((whiteFallback || useHull) && !best.empty()) break;
        cv::Mat filtered;
        if (useMedian) {
            const double coarseScale = std::min(1.0, 900.0 / std::max(image.cols, image.rows));
            cv::resize(image, filtered, {std::max(1, cvRound(image.cols * coarseScale)),
                                         std::max(1, cvRound(image.rows * coarseScale))}, 0, 0, cv::INTER_AREA);
            // Suppress narrow pen strokes and background markings while keeping page edges.
            cv::medianBlur(filtered, filtered, 5);
        }
        const auto& frame = useMedian ? filtered : preview;
        const double canvasArea = frame.total();
        const cv::Point2f middle((frame.cols - 1) * 0.5f, (frame.rows - 1) * 0.5f);
        const double halfDiagonal = std::max(1.0, length(middle));
        cv::Mat foreground;
        std::vector<std::vector<cv::Point>> contours;
        if (whiteFallback) {
            const auto inner = insideBlackFrame(preview);
            cv::inRange(preview(inner), cv::Scalar::all(235), cv::Scalar::all(255), foreground);
            const int lastRow = foreground.rows - 1;
            const int lastCol = foreground.cols - 1;
            if (!foreground.at<unsigned char>(0, 0) || !foreground.at<unsigned char>(lastRow, 0) ||
                !foreground.at<unsigned char>(0, lastCol) || !foreground.at<unsigned char>(lastRow, lastCol)) continue;
            cv::bitwise_not(foreground, foreground);
            cv::findContours(foreground, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, inner.tl());
        } else {
            cv::Canny(useMedian ? filtered : blurred, foreground, threshold, threshold * 3, 3, true);
            cv::morphologyEx(foreground, foreground, cv::MORPH_CLOSE, kernel);
            cv::findContours(foreground, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        }
        for (const auto& contour : contours) {
            const double area = cv::contourArea(contour);
            if (area < 0.035 * canvasArea || area > 0.90 * canvasArea) continue;
            const auto bounds = cv::boundingRect(contour);
            if (!whiteFallback && (bounds.x <= 1 || bounds.y <= 1 || bounds.br().x >= frame.cols - 1 ||
                bounds.br().y >= frame.rows - 1)) continue;

            std::vector<cv::Point> hull, polygon;
            if (useHull) cv::convexHull(contour, hull);
            const auto& outline = useHull ? hull : contour;
            const double outlineArea = useHull ? cv::contourArea(hull) : area;
            // The cover artwork can lead a contour inward, so try its convex envelope as a fallback.
            if (useHull && (outlineArea > 0.90 * canvasArea || area < 0.60 * outlineArea)) continue;
            cv::approxPolyDP(outline, polygon, 0.02 * cv::arcLength(outline, true), true);
            if (polygon.size() != 4 || !cv::isContourConvex(polygon) ||
                std::abs(cv::contourArea(polygon) - outlineArea) > 0.12 * outlineArea) continue;
            if (cv::contourArea(polygon, true) < 0) std::reverse(polygon.begin(), polygon.end());

            const Quad quad(polygon.begin(), polygon.end());
            double worstCosine = 0;
            int first = 0;
            double mostHorizontal = -2;
            for (int i = 0; i < 4; ++i) {
                const auto next = quad[(i + 1) % 4] - quad[i];
                const auto previous = quad[(i + 3) % 4] - quad[i];
                const double nextLength = length(next);
                worstCosine = std::max(worstCosine,
                    std::abs(previous.dot(next) / (length(previous) * nextLength)));
                if (next.x / nextLength > mostHorizontal) {
                    mostHorizontal = next.x / nextLength;
                    first = i;
                }
            }
            if (worstCosine > 0.55) continue;
            const double offset = length(centerOf(quad) - middle) / halfDiagonal;
            if (offset > 0.45) continue;
            const double score = area / canvasArea * (1 - offset) * (1 - 0.5 * worstCosine);
            if (score <= bestScore) continue;
            bestScore = score;
            best.clear();
            const float scaleX = static_cast<float>(image.cols) / frame.cols;
            const float scaleY = static_cast<float>(image.rows) / frame.rows;
            for (int i = 0; i < 4; ++i) {
                const auto p = quad[(first + i) % 4];
                best.emplace_back((p.x + 0.5f) * scaleX - 0.5f, (p.y + 0.5f) * scaleY - 0.5f);
            }
        }
    }
    if (best.empty()) throw std::runtime_error("No clear central rectangle found. Run rotate_object --pick INPUT OUTPUT.png to click four corners.");
    return best;
}

static cv::Mat targetMask(cv::Size canvas, const Quad& quad) {
    std::vector<cv::Point> pixels;
    for (auto p : quad) pixels.emplace_back(cvRound(p.x), cvRound(p.y));
    cv::Mat mask = cv::Mat::zeros(canvas, CV_8U);
    cv::fillConvexPoly(mask, pixels, 255);
    cv::dilate(mask, mask, cv::Mat(), {-1, -1}, 2); // Cover the antialiased edge and corner rounding.
    return mask;
}

static void validateCorners(cv::Size imageSize, const Quad& quad) {
    if (quad.size() != 4) throw std::runtime_error("Select all four corners first.");
    for (const auto& p : quad) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 ||
            p.x > imageSize.width - 1 || p.y > imageSize.height - 1)
            throw std::runtime_error("All corner coordinates must be inside the image.");
    }
    if (!cv::isContourConvex(quad) || cv::contourArea(quad, true) < 16)
        throw std::runtime_error("Enter distinct convex corners in clockwise order: TL TR BR BL.");
    for (int i = 0; i < 4; ++i) {
        if (length(quad[(i + 1) % 4] - quad[i]) < 4)
            throw std::runtime_error("Each side of the target must span at least four pixels.");
    }
}

// Find an intact patch for each exposed region, then match its lighting at the seam.
static void repairTexture(const cv::Mat& image, const cv::Mat& mask, const cv::Mat& exposed, cv::Mat output) {
    const cv::Rect canvas({}, image.size());
    const double scale = std::min(1.0, 480.0 / std::max(image.cols, image.rows));
    const cv::Size sampleSize(std::max(1, cvRound(image.cols * scale)),
                              std::max(1, cvRound(image.rows * scale)));
    const double sx = static_cast<double>(sampleSize.width) / image.cols;
    const double sy = static_cast<double>(sampleSize.height) / image.rows;
    const double pixelScale = std::max(1.0, std::max(image.cols, image.rows) / 1280.0);
    const int pad = cvRound(22 * pixelScale);
    cv::Mat sample, gray, blurred, features;
    cv::resize(image, sample, sampleSize, 0, 0, cv::INTER_AREA);
    cv::cvtColor(sample, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::GaussianBlur(gray, blurred, {}, 2);
    cv::merge(std::vector<cv::Mat>{gray - blurred, gray * 0.2f}, features);

    cv::Mat known, forbidden;
    cv::resize(mask, known, sampleSize, 0, 0, cv::INTER_AREA);
    cv::compare(known, 0, known, cv::CMP_EQ);
    cv::dilate(255 - known, forbidden, cv::Mat(), {-1, -1}, 2);
    forbidden.convertTo(forbidden, CV_32F, 1.0 / 255);


    const auto findPatch = [&](const cv::Rect& box, const cv::Mat& island) -> cv::Mat {
        const cv::Rect query(cv::Point(static_cast<int>(box.x * sx), static_cast<int>(box.y * sy)),
                             cv::Point(std::min(sampleSize.width, static_cast<int>(std::ceil(box.br().x * sx))),
                                       std::min(sampleSize.height, static_cast<int>(std::ceil(box.br().y * sy)))));
        const cv::Mat boundary = known(query);
        const int samples = cv::countNonZero(boundary);
        cv::Rect donor;
        {
            cv::Mat scores, overlap, footprint;
            cv::resize(island, footprint, query.size(), 0, 0, cv::INTER_AREA);
            cv::compare(footprint, 0, footprint, cv::CMP_GT);
            footprint.convertTo(footprint, CV_32F, 1.0 / 255);
            cv::matchTemplate(forbidden, footprint, overlap, cv::TM_CCORR);
            if (samples >= 16) cv::matchTemplate(features, features(query), scores, cv::TM_SQDIFF, boundary);
            else scores = cv::Mat::zeros(overlap.size(), CV_32F);
            double best = 200.0 * std::max(16, samples);
            for (int y = 0; y < scores.rows; ++y) {
                for (int x = 0; x < scores.cols; ++x) {
                    if (overlap.at<float>(y, x) > 0.5f) continue;
                    const int dx = x - query.x, dy = y - query.y;
                    const double distance = std::hypot(dx, dy) / std::max(sampleSize.width, sampleSize.height);
                    const double score = std::max(0.0f, scores.at<float>(y, x)) + 16 * std::max(16, samples) * distance * distance;
                    if (score >= best) continue;
                    const cv::Rect candidate = box + cv::Point(cvRound(dx / sx), cvRound(dy / sy));
                    if ((candidate & canvas) != candidate || cv::norm(mask(candidate), cv::NORM_INF, island)) continue;
                    best = score;
                    donor = candidate;
                }
            }
        }
        if (donor.empty()) return {};

        const cv::Mat unobserved = mask(box) | mask(donor);
        cv::Mat texture, residual, weight;
        image(donor).convertTo(texture, CV_32FC3);
        image(box).convertTo(residual, CV_32FC3);
        residual -= texture;
        const cv::Scalar average = cv::mean(residual, 255 - unobserved);
        residual.setTo(cv::Scalar::all(0), unobserved);
        unobserved.convertTo(weight, CV_32F, -1.0 / 255, 1);
        cv::GaussianBlur(residual, residual, {}, 8 * pixelScale, 0, cv::BORDER_REPLICATE);
        cv::GaussianBlur(weight, weight, {}, 8 * pixelScale, 0, cv::BORDER_REPLICATE);
        const cv::Vec3f prior(average[0], average[1], average[2]);
        for (int y = 0; y < box.height; ++y) {
            for (int x = 0; x < box.width; ++x) {
                if (!island.at<unsigned char>(y, x)) continue;
                texture.at<cv::Vec3f>(y, x) += (residual.at<cv::Vec3f>(y, x) + 0.015f * prior) /
                                               (weight.at<float>(y, x) + 0.015f);
            }
        }
        cv::Mat corrected;
        texture.convertTo(corrected, CV_8UC3);
        return corrected;
    };

    cv::Mat labels, stats, centroids, fallback;
    const int count = cv::connectedComponentsWithStats(exposed, labels, stats, centroids);
    const auto fillSmooth = [&](const cv::Rect& box) {
        if (fallback.empty()) cv::inpaint(image, mask, fallback, 5, cv::INPAINT_TELEA);
        return fallback(box);
    };
    const auto padded = [&](const cv::Rect& box) {
        return (cv::Rect(box.tl() - cv::Point(pad, pad), box.size() + cv::Size(2 * pad, 2 * pad)) & canvas);
    };
    const int tileSize = cvRound(84 * pixelScale);
    for (int id = 1; id < count; ++id) {
        const auto* region = stats.ptr<int>(id);
        const cv::Rect bounds(region[0], region[1], region[2], region[3]);
        const auto box = padded(bounds);
        const cv::Mat island = labels(box) == id;
        const cv::Mat whole = findPatch(box, island);
        if (!whole.empty()) {
            whole.copyTo(output(box), island);
            continue;
        }
        if (bounds.width <= tileSize && bounds.height <= tileSize) {
            fillSmooth(box).copyTo(output(box), island);
            continue;
        }

        // Overlap smaller patches so a wide repair does not need one large intact donor.
        cv::Mat sum = cv::Mat::zeros(bounds.size(), CV_32FC3);
        cv::Mat total = cv::Mat::zeros(bounds.size(), CV_32F);
        for (int y = bounds.y; y < bounds.br().y; y += tileSize) {
            for (int x = bounds.x; x < bounds.br().x; x += tileSize) {
                const cv::Rect core = cv::Rect(x, y, tileSize, tileSize) & bounds;
                const auto tile = padded(core) & bounds;
                const cv::Mat piece = labels(tile) == id;
                if (!cv::countNonZero(piece)) continue;
                const auto search = padded(tile);
                const cv::Point offset = tile.tl() - search.tl();
                cv::Mat footprint = cv::Mat::zeros(search.size(), CV_8U);
                piece.copyTo(footprint(cv::Rect(offset, tile.size())));
                const cv::Mat donors = findPatch(search, footprint);
                if (donors.empty()) continue;
                for (int j = 0; j < tile.height; ++j) {
                    for (int i = 0; i < tile.width; ++i) {
                        if (!piece.at<unsigned char>(j, i)) continue;
                        const cv::Point p = tile.tl() + cv::Point(i, j);
                        const float wx = 1.0f - static_cast<float>(std::max({core.x - p.x, p.x - core.br().x + 1, 0})) / (pad + 1);
                        const float wy = 1.0f - static_cast<float>(std::max({core.y - p.y, p.y - core.br().y + 1, 0})) / (pad + 1);
                        const float weight = wx * wy;
                        const cv::Point local = p - bounds.tl();
                        sum.at<cv::Vec3f>(local) += weight * cv::Vec3f(donors.at<cv::Vec3b>(offset + cv::Point(i, j)));
                        total.at<float>(local) += weight;
                    }
                }
            }
        }
        const auto inRegion = island(bounds - box.tl());
        for (int y = 0; y < bounds.height; ++y) {
            for (int x = 0; x < bounds.width; ++x) {
                if (!inRegion.at<unsigned char>(y, x)) continue;
                const cv::Point point(x, y);
                const float weight = total.at<float>(point);
                const auto pixel = weight > 0 ? cv::Vec3b(sum.at<cv::Vec3f>(point) / weight)
                                              : fillSmooth(bounds).at<cv::Vec3b>(point);
                output.at<cv::Vec3b>(point + bounds.tl()) = pixel;
            }
        }
    }
}

static cv::Mat straighten(const cv::Mat& image, const Quad& quad, int shadow = 0) {
    validateCorners(image.size(), quad);
    const double w = (length(quad[1] - quad[0]) + length(quad[2] - quad[3])) * 0.5;
    const double h = (length(quad[3] - quad[0]) + length(quad[2] - quad[1])) * 0.5;
    auto inner = insideBlackFrame(image);
    for (const auto& point : quad) {
        if (!inner.contains(cv::Point(cvRound(point.x), cvRound(point.y)))) {
            inner = cv::Rect({}, image.size());
            break;
        }
    }
    const double scale = std::min({1.0, (inner.width - 1) / w, (inner.height - 1) / h});
    const int width = std::max(2, cvRound(w * scale) + 1);
    const int height = std::max(2, cvRound(h * scale) + 1);
    const auto center = centerOf(quad);
    const cv::Rect dest(std::clamp(cvRound(center.x - (width - 1) * 0.5), inner.x, inner.br().x - width),
                        std::clamp(cvRound(center.y - (height - 1) * 0.5), inner.y, inner.br().y - height),
                        width, height);
    const float right = static_cast<float>(width - 1);
    const float bottom = static_cast<float>(height - 1);
    const Quad upright{{0, 0}, {right, 0}, {right, bottom}, {0, bottom}};
    const cv::Point2f topLeft(static_cast<float>(dest.x), static_cast<float>(dest.y));
    bool aligned = true;
    for (int i = 0; i < 4; ++i)
        aligned = aligned && length(quad[i] - (upright[i] + topLeft)) <= 1;
    if (aligned && shadow == 0) return image;

    cv::Mat patch;
    cv::warpPerspective(image, patch, cv::getPerspectiveTransform(quad, upright),
                        dest.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::Mat mask = targetMask(image.size(), quad);
    cv::Mat distance;
    if (shadow > 0) {
        cv::distanceTransform(255 - mask(inner), distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
        cv::compare(distance, shadow, mask(inner), cv::CMP_LE);
    }
    cv::Mat exposed = mask.clone();
    exposed(dest).setTo(0);
    cv::Mat output = image.clone();
    if (cv::countNonZero(exposed(inner))) {
        cv::Mat ring;
        cv::dilate(mask(inner), ring, cv::getStructuringElement(cv::MORPH_RECT, {11, 11}),
                   {-1, -1}, 1, cv::BORDER_ISOLATED);
        ring -= mask(inner);
        const int ringPixels = cv::countNonZero(ring);
        if (!ringPixels) throw std::runtime_error("Target leaves no surrounding background to sample.");
        cv::Scalar mean, deviation;
        cv::meanStdDev(image(inner), mean, deviation, ring);
        cv::Mat white;
        cv::inRange(image(inner), cv::Scalar::all(235), cv::Scalar::all(255), white);
        cv::bitwise_and(white, ring, white);
        if (cv::countNonZero(white) >= 0.98 * ringPixels) {
            output(inner).setTo(cv::mean(image(inner), white), exposed(inner));
        } else if (std::max({deviation[0], deviation[1], deviation[2]}) <= 1) {
            output(inner).setTo(mean, exposed(inner));
        } else {
            repairTexture(image(inner), mask(inner), exposed(inner), output(inner));
        }
    }
    if (!distance.empty()) {
        const double feather = std::max(1.0, 0.3 * shadow);
        auto frame = output(inner);
        for (int y = 0; y < frame.rows; ++y) {
            const auto* distances = distance.ptr<float>(y);
            const auto* edited = exposed.ptr<unsigned char>(inner.y + y) + inner.x;
            const auto* source = image.ptr<cv::Vec3b>(inner.y + y) + inner.x;
            auto* pixels = frame.ptr<cv::Vec3b>(y);
            for (int x = 0; x < frame.cols; ++x) {
                if (!edited[x]) continue;
                double alpha = std::max(0.0, (shadow - distances[x]) / feather);
                if (alpha >= 1) continue;
                alpha = alpha * alpha * (3 - 2 * alpha);
                for (int c = 0; c < 3; ++c)
                    pixels[x][c] = cv::saturate_cast<unsigned char>(alpha * pixels[x][c] + (1 - alpha) * source[x][c]);
            }
        }
    }
    patch.copyTo(output(dest));
    return output;
}

static Quad originalCorners(const std::vector<cv::Point>& clicks, cv::Rect preview, cv::Size original) {
    Quad corners;
    const double scaleX = static_cast<double>(original.width - 1) / std::max(1, preview.width - 1);
    const double scaleY = static_cast<double>(original.height - 1) / std::max(1, preview.height - 1);
    for (const auto& click : clicks)
        corners.emplace_back(static_cast<float>((click.x - preview.x) * scaleX),
                             static_cast<float>((click.y - preview.y) * scaleY));
    return corners;
}

static Quad pickCorners(const cv::Mat& image) {
    const char* window = "Rotate object - Select corners";
    const char* labels[] = {"TL", "TR", "BR", "BL"};
    // shortcut: fit the whole image in a fixed preview, add zoom if corners need pixel-level editing.
    const double scale = std::min({1.0, 960.0 / image.cols, 560.0 / image.rows});
    const cv::Size preview(std::max(1, cvRound(image.cols * scale)), std::max(1, cvRound(image.rows * scale)));
    const int width = std::max(500, preview.width);
    const cv::Rect imageArea((width - preview.width) / 2, 60, preview.width, preview.height);
    cv::Mat backdrop(preview.height + imageArea.y, width, CV_8UC3, cv::Scalar(30, 30, 30));
    cv::resize(image, backdrop(imageArea), preview, 0, 0, cv::INTER_AREA);
    const cv::Scalar light(245, 245, 245);
    const int font = cv::FONT_HERSHEY_SIMPLEX;
    cv::putText(backdrop, "Click TL, TR, BR, BL in upright order", {12, 19}, font, 0.52, light, 1, cv::LINE_AA);
    cv::putText(backdrop, "Enter: save   Backspace/right click: undo   R: reset   Esc: cancel",
                {12, 37}, font, 0.45, light, 1, cv::LINE_AA);

    struct Selection {
        cv::Rect imageArea;
        std::vector<cv::Point> clicks;
        std::string error;
        bool redraw = true;
    } selection{imageArea};
    selection.clicks.reserve(4);
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(window, [](int event, int x, int y, int, void* context) {
        auto& s = *static_cast<Selection*>(context);
        if (event == cv::EVENT_LBUTTONDOWN && s.clicks.size() < 4 && s.imageArea.contains({x, y}))
            s.clicks.emplace_back(x, y);
        else if (event == cv::EVENT_RBUTTONDOWN && !s.clicks.empty())
            s.clicks.pop_back();
        else
            return;
        s.error.clear();
        s.redraw = true;
    }, &selection);

    for (;;) {
        auto& clicks = selection.clicks;
        if (selection.redraw) {
            cv::Mat display = backdrop.clone();
            const cv::Scalar accent(35, 234, 255);
            if (clicks.size() > 1) cv::polylines(display, clicks, clicks.size() == 4, accent, 2, cv::LINE_AA);
            for (std::size_t i = 0; i < clicks.size(); ++i) {
                cv::circle(display, clicks[i], 5, cv::Scalar::all(0), cv::FILLED, cv::LINE_AA);
                cv::circle(display, clicks[i], 4, accent, 2, cv::LINE_AA);
                const int labelX = std::clamp(clicks[i].x + 8, 5, width - 50);
                const int labelY = std::max(imageArea.y + 14, clicks[i].y - 8);
                const auto label = std::to_string(i + 1) + " " + labels[i];
                cv::putText(display, label, {labelX, labelY}, font, 0.52, cv::Scalar::all(0), 3, cv::LINE_AA);
                cv::putText(display, label, {labelX, labelY}, font, 0.52, accent, 1, cv::LINE_AA);
            }
            const std::string status = !selection.error.empty() ? selection.error :
                clicks.size() < 4 ? std::string("Next corner: ") + labels[clicks.size()] : "4 corners selected. Press Enter to save.";
            cv::putText(display, status, {12, 54}, font, 0.46, accent, 1, cv::LINE_AA);
            cv::imshow(window, display);
            selection.redraw = false;
        }
        const int key = cv::waitKey(40);
        if (cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1) return {};
        if (key == 27) {
            cv::destroyWindow(window);
            return {};
        }
        if (key == 13 || key == 10) {
            auto corners = originalCorners(clicks, imageArea, image.size());
            try {
                validateCorners(image.size(), corners);
            } catch (const std::runtime_error&) {
                selection.error = clicks.size() < 4 ? "Select four corners first." : "Check corner order and spacing. Undo or reset.";
                selection.redraw = true;
                continue;
            }
            cv::destroyWindow(window);
            return corners;
        }
        if (key == 'r' || key == 'R' || key == 8) {
            if (key != 8) clicks.clear();
            else if (!clicks.empty()) clicks.pop_back();
            selection.error.clear();
            selection.redraw = true;
        }
    }
}

static void selfTest() {
    const cv::Rect preview(40, 60, 201, 101);
    const auto mapped = originalCorners({{40, 60}, {240, 60}, {240, 160}, {40, 160}}, preview, {801, 401});
    if (mapped != Quad{{0, 0}, {800, 0}, {800, 400}, {0, 400}})
        throw std::runtime_error("Self-test: scaled click coordinates did not map to the original image.");
    for (int kind : {0, 1, 2}) {
        const cv::Size canvas(420, 360);
        cv::Mat scene(canvas, CV_8UC3, cv::Scalar(255, 255, 255));
        if (kind != 0) {
            for (int y = 0; y < scene.rows; ++y) {
                for (int x = 0; x < scene.cols; ++x) {
                    const double grain = std::sin(0.24 * y + std::sin(0.025 * x));
                    scene.at<cv::Vec3b>(y, x) = {cv::saturate_cast<unsigned char>(94 + 14 * grain),
                                               cv::saturate_cast<unsigned char>(146 + 19 * grain),
                                               cv::saturate_cast<unsigned char>(196 + 25 * grain)};
                }
            }
        }
        const cv::Mat clean = kind == 1 ? scene.clone() : cv::Mat();
        Quad corners = kind == 2 ? Quad{{149, 69}, {277, 85}, {286, 287}, {120, 267}}
                                 : Quad{{143, 83}, {321, 148}, {277, 270}, {99, 205}};
        const cv::Scalar cover(35, 65, 100);
        const cv::Scalar marker(205, 155, 35);
        cv::Mat book(111, 151, CV_8UC3, cover);
        cv::rectangle(book, {14, 10, 40, 25}, marker, cv::FILLED);
        const Quad flat{{0, 0}, {150, 0}, {150, 110}, {0, 110}};
        const auto transform = cv::getPerspectiveTransform(flat, corners);
        cv::warpPerspective(book, scene, transform, canvas, cv::INTER_NEAREST, cv::BORDER_TRANSPARENT);
        const auto detected = detectQuad(scene);
        for (int i = 0; i < 4; ++i) {
            if (length(detected[i] - corners[i]) > 5)
                throw std::runtime_error("Self-test: automatic corner detection failed.");
        }
        const auto output = straighten(scene, detected);
        cv::Mat rectified;
        cv::inRange(output, cover, cover, rectified);
        const auto rectangle = cv::boundingRect(rectified);
        if (output.size() != canvas || rectangle.empty() ||
            cv::countNonZero(rectified(rectangle)) < 0.85 * rectangle.area() ||
            (rectangle.width < rectangle.height) != (kind == 2))
            throw std::runtime_error("Self-test: target did not become an upright rectangle.");
        cv::Mat markers;
        cv::inRange(output, marker, marker, markers);
        const auto label = cv::boundingRect(markers);
        if (label.empty() || label.x >= rectangle.x + rectangle.width / 2 ||
            label.y >= rectangle.y + rectangle.height / 2)
            throw std::runtime_error("Self-test: target's top-left marker did not stay upright.");
        auto affected = targetMask(canvas, detected);
        affected(rectangle).setTo(255);
        if (cv::norm(scene, output, cv::NORM_INF, 255 - affected) != 0)
            throw std::runtime_error("Self-test: pixels outside both target positions changed.");
        cv::Mat exposed = targetMask(canvas, corners);
        exposed(rectangle).setTo(0);
        if (kind == 0 && cv::norm(output, cv::Mat(canvas, CV_8UC3, cv::Scalar::all(255)), cv::NORM_INF, exposed) != 0)
            throw std::runtime_error("Self-test: exposed white background was not restored.");
        if (kind == 1) {
            const auto original = targetMask(canvas, detected);
            cv::Mat distance;
            cv::distanceTransform(255 - original, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
            cv::Mat band = (distance > 0) & (distance <= 8);
            cv::Mat shaded = scene.clone();
            cv::subtract(shaded, cv::Scalar::all(46), shaded, band);
            constexpr int radius = 24;
            const auto repaired = straighten(shaded, detected, radius);
            band(rectangle).setTo(0);
            cv::Mat unaffected = distance > radius;
            unaffected(rectangle).setTo(0);
            if (cv::norm(repaired, shaded, cv::NORM_INF, unaffected) != 0 ||
                cv::norm(repaired, clean, cv::NORM_L1, band) >= 0.65 * cv::norm(shaded, clean, cv::NORM_L1, band))
                throw std::runtime_error("Self-test: old shadow was not removed within its repair radius.");

            cv::Mat eroded, smooth;
            cv::erode(exposed, eroded, cv::Mat(), {-1, -1}, 4);
            cv::inpaint(scene, targetMask(canvas, corners), smooth, 5, cv::INPAINT_TELEA);
            if (cv::norm(output, clean, cv::NORM_L1, eroded) >= cv::norm(smooth, clean, cv::NORM_L1, eroded))
                throw std::runtime_error("Self-test: texture repair did not improve on smooth filling.");
        }
    }
    cv::Mat framed(240, 240, CV_8UC3, cv::Scalar::all(0));
    const cv::Rect inside(2, 2, 236, 236);
    framed(inside).setTo(cv::Scalar::all(255));
    const std::vector<cv::Point> tightQuad{{34, 2}, {237, 34}, {205, 237}, {2, 205}};
    cv::fillConvexPoly(framed, tightQuad, cv::Scalar(35, 65, 100));
    const auto detected = detectQuad(framed);
    for (int i = 0; i < 4; ++i) {
        if (length(detected[i] - cv::Point2f(tightQuad[i])) > 2)
            throw std::runtime_error("Self-test: frame obscured a target corner.");
    }
    const auto fixed = straighten(framed, detected);
    if (cv::norm(fixed.row(1), framed.row(1), cv::NORM_INF) != 0 ||
        fixed.at<cv::Vec3b>(3, 34) != cv::Vec3b(255, 255, 255))
        throw std::runtime_error("Self-test: the black frame affected white background repair.");

    cv::Mat notched(360, 420, CV_8UC3, cv::Scalar(160, 182, 195));
    const std::vector<cv::Point> notchedOutline{{94, 118}, {297, 72}, {313, 156}, {238, 182},
                                                {319, 194}, {332, 261}, {132, 302}};
    cv::fillPoly(notched, std::vector<std::vector<cv::Point>>{notchedOutline}, cv::Scalar(146, 85, 35));
    const Quad outerCorners{{94, 118}, {297, 72}, {332, 261}, {132, 302}};
    const auto recovered = detectQuad(notched);
    for (int i = 0; i < 4; ++i) {
        if (length(recovered[i] - outerCorners[i]) > 4)
            throw std::runtime_error("Self-test: convex hull did not recover the outer corners.");
    }

    cv::Mat patterned(410, 370, CV_8UC3, cv::Scalar(155, 160, 168));
    const std::vector<cv::Point> page{{112, 64}, {321, 109}, {262, 354}, {48, 300}};
    cv::fillConvexPoly(patterned, page, cv::Scalar(179, 184, 192));
    for (int y = 27; y < 400; y += 12)
        cv::line(patterned, {0, y}, {369, y + 35}, cv::Scalar(108, 87, 188));
    cv::putText(patterned, "Handwritten page", {133, 147}, cv::FONT_HERSHEY_SCRIPT_SIMPLEX,
                0.54, cv::Scalar(60, 47, 39));
    cv::putText(patterned, "Example ink", {100, 198}, cv::FONT_HERSHEY_SCRIPT_SIMPLEX,
                0.65, cv::Scalar(60, 47, 39));
    const auto pageCorners = detectQuad(patterned);
    for (int i = 0; i < 4; ++i) {
        if (length(pageCorners[i] - cv::Point2f(page[i])) > 4)
            throw std::runtime_error("Self-test: thin markings obscured a page corner.");
    }

    bool rejected = false;
    try { detectQuad(cv::Mat(180, 220, CV_8UC3, cv::Scalar::all(255))); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("Self-test: a blank image was mistaken for a target.");
    std::cout << "Synthetic white, wood-grain, shadow, perspective, black-frame, patterned-page, and blank-image checks passed.\n";
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        if (argc == 2 && fs::path(argv[1]) == "--self-test") {
            selfTest();
            return 0;
        }
        int shadow = 0;
        if (argc > 1 && fs::path(argv[1]) == "--shadow") {
            if (argc < 3) throw std::runtime_error("Pass an integer pixel width after --shadow.");
            const auto value = fs::path(argv[2]).native();
            std::size_t end = 0;
            shadow = std::stoi(value, &end);
            if (end != value.size() || shadow < 0)
                throw std::runtime_error("Shadow width must be a nonnegative integer in pixels.");
            argc -= 2;
            argv += 2;
        }
        const bool pick = argc > 1 && fs::path(argv[1]) == "--pick";
        if (pick ? argc != 4 : (argc != 3 && argc != 11)) {
            std::cout << "Usage: rotate_object [--shadow PIXELS] INPUT OUTPUT.png [TL_X TL_Y TR_X TR_Y BR_X BR_Y BL_X BL_Y]\n"
                      << "       rotate_object [--shadow PIXELS] --pick INPUT OUTPUT.png\n"
                      << "       rotate_object --self-test\n";
            return argc == 1 || (argc == 2 && fs::path(argv[1]) == "--help") ? 0 : 2;
        }
        const auto source = readImage(argv[pick ? 2 : 1]);
        Quad corners;
        if (pick) {
            corners = pickCorners(source);
            if (corners.empty()) {
                std::cout << "Selection cancelled.\n";
                return 0;
            }
        } else if (argc == 3) {
            corners = detectQuad(source);
        } else {
            for (int i = 3; i < argc; i += 2) {
                const auto x = fs::path(argv[i]).native();
                const auto y = fs::path(argv[i + 1]).native();
                std::size_t xEnd = 0, yEnd = 0;
                const auto px = std::stof(x, &xEnd);
                const auto py = std::stof(y, &yEnd);
                if (xEnd != x.size() || yEnd != y.size()) throw std::runtime_error("Invalid corner coordinate.");
                corners.emplace_back(px, py);
            }
        }
        writePng(argv[pick ? 3 : 2], straighten(source, corners, shadow));
        std::cout << "Saved PNG. Corners (TL TR BR BL):";
        for (const auto& p : corners) std::cout << ' ' << p.x << ',' << p.y;
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
