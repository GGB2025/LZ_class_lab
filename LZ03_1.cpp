// 作业：用 Canny 做边缘检测，并用最小二乘法拟合物件上、下两条平行的边缘
// 输出两个窗口：
//   1) Canny Edge     —— Canny 算法的边缘检测结果
//   2) Fitted Lines   —— 原图上用黄色叠加拟合出的两条平行边缘，并在图像下方完整显示拟合出的函数表达式

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// 直线模型 y = kx + b
struct LineFit
{
    double k = 0.0;   // 斜率
    double b = 0.0;   // 截距
};

// 普通最小二乘拟合 y = kx + b（正规方程的闭式解）
// k = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)² ，b = ȳ - k·x̄
LineFit fitLineLeastSquares(const std::vector<cv::Point2d>& points)
{
    LineFit fit;
    if (points.size() < 2)
        return fit;

    double meanX = 0.0;
    double meanY = 0.0;
    for (size_t i = 0; i < points.size(); ++i)
    {
        meanX += points[i].x;
        meanY += points[i].y;
    }
    meanX /= static_cast<double>(points.size());
    meanY /= static_cast<double>(points.size());

    double sxy = 0.0;   // Σ(xi - x̄)(yi - ȳ)
    double sxx = 0.0;   // Σ(xi - x̄)²
    for (size_t i = 0; i < points.size(); ++i)
    {
        const double dx = points[i].x - meanX;
        sxy += dx * (points[i].y - meanY);
        sxx += dx * dx;
    }
    if (sxx < 1e-9)
        return fit;

    fit.k = sxy / sxx;
    fit.b = meanY - fit.k * meanX;
    return fit;
}

// 带异常点剔除的最小二乘：拟合 -> 剔除残差大于 tolerance 的点 -> 重新拟合，迭代几次。
// 边缘点落在整像素行上，本身是阶梯状的，残差约 ±0.5 像素，因此容差取 1.5 像素，
// 既能保留真实边缘，又能去掉两端圆弧和内部纹理造成的误点。
LineFit fitLineRobust(const std::vector<cv::Point2d>& points, double tolerance,
                      std::vector<cv::Point2d>& inliers)
{
    inliers = points;
    LineFit fit = fitLineLeastSquares(inliers);

    const int maxIterations = 5;
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        std::vector<cv::Point2d> kept;
        for (size_t i = 0; i < inliers.size(); ++i)
        {
            const double residual = std::fabs(inliers[i].y - (fit.k * inliers[i].x + fit.b));
            if (residual <= tolerance)
                kept.push_back(inliers[i]);
        }
        if (kept.size() == inliers.size() || kept.size() < 2)
            break;
        inliers.swap(kept);
        fit = fitLineLeastSquares(inliers);
    }
    return fit;
}

// 平行约束的最小二乘：两条边缘共用同一个斜率 k，只允许截距不同
// 目标函数 E = Σ(yt - k·xt - bt)² + Σ(yb - k·xb - bb)²
// 先对 bt、bb 求偏导并令其为 0，得 bt = ȳt - k·x̄t，bb = ȳb - k·x̄b；
// 代回目标函数后对 k 求导，得到闭式解
// k = [Σ(xt - x̄t)(yt - ȳt) + Σ(xb - x̄b)(yb - ȳb)] / [Σ(xt - x̄t)² + Σ(xb - x̄b)²]
void fitParallelLines(const std::vector<cv::Point2d>& upper,
                      const std::vector<cv::Point2d>& lower,
                      double& k, double& bUpper, double& bLower)
{
    k = 0.0;
    bUpper = 0.0;
    bLower = 0.0;
    if (upper.size() < 2 || lower.size() < 2)
        return;

    double meanXu = 0.0, meanYu = 0.0, meanXl = 0.0, meanYl = 0.0;
    for (size_t i = 0; i < upper.size(); ++i) { meanXu += upper[i].x; meanYu += upper[i].y; }
    for (size_t i = 0; i < lower.size(); ++i) { meanXl += lower[i].x; meanYl += lower[i].y; }
    meanXu /= static_cast<double>(upper.size());
    meanYu /= static_cast<double>(upper.size());
    meanXl /= static_cast<double>(lower.size());
    meanYl /= static_cast<double>(lower.size());

    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i = 0; i < upper.size(); ++i)
    {
        const double dx = upper[i].x - meanXu;
        numerator += dx * (upper[i].y - meanYu);
        denominator += dx * dx;
    }
    for (size_t i = 0; i < lower.size(); ++i)
    {
        const double dx = lower[i].x - meanXl;
        numerator += dx * (lower[i].y - meanYl);
        denominator += dx * dx;
    }
    if (denominator < 1e-9)
        return;

    k = numerator / denominator;
    bUpper = meanYu - k * meanXu;
    bLower = meanYl - k * meanXl;
}

// 从 Canny 边缘图中按列提取上、下轮廓点：
// 每一列最上方的边缘点属于上边缘，最下方的边缘点属于下边缘。
// 只保留在这一列里跨越了若干行的列，避免只剩单个点（例如左右两侧的近垂直轮廓）时产生重复点。
void extractEdgePoints(const cv::Mat& edges,
                       std::vector<cv::Point2d>& upper,
                       std::vector<cv::Point2d>& lower)
{
    upper.clear();
    lower.clear();

    const int minSpan = 5;   // 同一列里上、下边缘点至少相差的行数
    for (int x = 0; x < edges.cols; ++x)
    {
        int top = -1;
        int bottom = -1;
        for (int y = 0; y < edges.rows; ++y)
        {
            if (edges.at<uchar>(y, x) == 0)
                continue;
            if (top < 0)
                top = y;
            bottom = y;
        }
        if (top < 0 || bottom - top < minSpan)
            continue;

        upper.push_back(cv::Point2d(x, top));
        lower.push_back(cv::Point2d(x, bottom));
    }
}

// 在信息栏里绘制一行文字：按可用宽度自动缩放字号，保证整行文字完整显示而不被裁切。
// cv::getTextSize 在 fontScale = 1.0 时量出的宽度与实际字号成线性关系，可直接按比例换算。
void putFittedText(cv::Mat& canvas, const std::string& text, int x, int y,
                   int maxWidth, double maxFontScale, const cv::Scalar& color)
{
    const int thickness = 1;
    const cv::Size base = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 1.0, thickness, nullptr);
    double fontScale = maxFontScale;
    if (base.width > 0 && base.width * fontScale > maxWidth)
        fontScale = static_cast<double>(maxWidth) / base.width;

    cv::putText(canvas, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                fontScale, color, thickness, cv::LINE_AA);
}

int main(int argc, char* argv[])
{
    // 默认读取 edge.png，也可以在命令行传入其它图片路径
    const std::string imagePath = (argc > 1) ? argv[1] : "edge.png";

    try
    {
        cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (src.empty())
        {
            std::cerr << "无法读取图片: " << imagePath << std::endl;
            std::cerr << "请检查图片路径和当前工作目录。" << std::endl;
            return 1;
        }

        // 1. 灰度化 + 高斯平滑：Canny 的输入要求单通道，平滑可抑制噪声
        cv::Mat gray;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        cv::Mat blurred;
        cv::GaussianBlur(gray, blurred, cv::Size(3, 3), 0);

        // 2. Canny 边缘检测：低阈值 40、高阈值 120（高:低 ≈ 3:1）
        cv::Mat edges;
        cv::Canny(blurred, edges, 40, 120);

        // 3. 按列提取上、下边缘点
        std::vector<cv::Point2d> upperPoints;
        std::vector<cv::Point2d> lowerPoints;
        extractEdgePoints(edges, upperPoints, lowerPoints);
        if (upperPoints.size() < 2 || lowerPoints.size() < 2)
        {
            std::cerr << "边缘点不足，无法拟合直线。" << std::endl;
            return 1;
        }

        // 4. 分别用最小二乘拟合上下边缘（先剔除异常点），得到两条直线的独立方程
        const double tolerance = 1.5;   // 残差容差（像素）
        std::vector<cv::Point2d> upperInliers;
        std::vector<cv::Point2d> lowerInliers;
        const LineFit upperFit = fitLineRobust(upperPoints, tolerance, upperInliers);
        const LineFit lowerFit = fitLineRobust(lowerPoints, tolerance, lowerInliers);

        // 5. 平行约束的最小二乘：两条边缘本来是平行的，共用同一个斜率 k 重新拟合，
        //    这样得到的两个方程严格平行
        double k = 0.0;
        double bUpper = 0.0;
        double bLower = 0.0;
        fitParallelLines(upperInliers, lowerInliers, k, bUpper, bLower);

        // 平行线的垂直间距 = |b1 - b2| / sqrt(1 + k²)
        const double distance = std::fabs(bLower - bUpper) / std::sqrt(1.0 + k * k);

        const int cols = src.cols;
        const int rows = src.rows;

        // 6. 显示用的等比放大：x、y 共用同一个 scale，显示图的宽高比与原图完全一致。
        //    原图只有 108x48，这里整体放大 2 倍（不拉伸、不改变比例）。
        const int scale = 2;
        const cv::Size displaySize(cols * scale, rows * scale);

        // 窗口一：Canny 边缘检测结果
        cv::Mat edgeView;
        cv::resize(edges, edgeView, displaySize, 0, 0, cv::INTER_NEAREST);

        // 7. 窗口二：在放大后的原图上用黄色叠加两条拟合直线
        cv::Mat overlay;
        cv::resize(src, overlay, displaySize, 0, 0, cv::INTER_LINEAR);

        const cv::Scalar yellow(0, 255, 255);
        const cv::Scalar green(0, 255, 0);

        // 用到的边缘点：绿色小圆点，说明拟合数据来自 Canny 边缘
        for (size_t i = 0; i < upperInliers.size(); ++i)
            cv::circle(overlay, cv::Point(cvRound(upperInliers[i].x * scale), cvRound(upperInliers[i].y * scale)),
                       1, green, -1, cv::LINE_AA);
        for (size_t i = 0; i < lowerInliers.size(); ++i)
            cv::circle(overlay, cv::Point(cvRound(lowerInliers[i].x * scale), cvRound(lowerInliers[i].y * scale)),
                       1, green, -1, cv::LINE_AA);

        // 两条平行线从 x = 0 画到 x = cols-1，把整个函数完整画出来
        cv::Point p1(0, cvRound(bUpper));
        cv::Point p2(cols - 1, cvRound(k * (cols - 1.0) + bUpper));
        cv::Point p3(0, cvRound(bLower));
        cv::Point p4(cols - 1, cvRound(k * (cols - 1.0) + bLower));
        cv::clipLine(cv::Size(cols, rows), p1, p2);
        cv::clipLine(cv::Size(cols, rows), p3, p4);

        // 放大后线宽跟着放大：2 倍显示时用 2 像素，更大倍率用 3 像素
        const int lineThickness = (scale >= 4) ? 3 : 2;
        cv::line(overlay, cv::Point(cvRound(p1.x * scale), cvRound(p1.y * scale)),
                 cv::Point(cvRound(p2.x * scale), cvRound(p2.y * scale)), yellow, lineThickness, cv::LINE_AA);
        cv::line(overlay, cv::Point(cvRound(p3.x * scale), cvRound(p3.y * scale)),
                 cv::Point(cvRound(p4.x * scale), cvRound(p4.y * scale)), yellow, lineThickness, cv::LINE_AA);

        // 8. 把拟合出的两个函数表达式写在图像下方的信息栏里，
        //    避免文字压住本来就很小（108x48）的原图和拟合直线
        std::ostringstream textUpper;
        std::ostringstream textLower;
        std::ostringstream textSlope;
        std::ostringstream textGap;
        textUpper.setf(std::ios::fixed);
        textUpper.precision(4);
        textLower.setf(std::ios::fixed);
        textLower.precision(4);
        textSlope.setf(std::ios::fixed);
        textSlope.precision(4);
        textGap.setf(std::ios::fixed);
        textGap.precision(4);
        textUpper << "upper edge: y = " << k << "x + (" << bUpper << ")";
        textLower << "lower edge: y = " << k << "x + (" << bLower << ")";
        textSlope << "k = " << k << " , angle = " << std::atan(k) * 180.0 / CV_PI << " deg";
        textGap << "gap = " << distance << " px";

        // 信息栏共 4 行文字，行距 22 像素
        const int lineHeight = 22;
        const int infoHeight = lineHeight * 4 + 14;
        cv::Mat canvas(overlay.rows + infoHeight, overlay.cols, CV_8UC3, cv::Scalar(24, 24, 24));
        overlay.copyTo(canvas(cv::Rect(0, 0, overlay.cols, overlay.rows)));
        // 图像区与文字区之间画一条分隔线：文字区只是附加信息条，图像区本身保持原图比例
        cv::line(canvas, cv::Point(0, overlay.rows), cv::Point(canvas.cols - 1, overlay.rows),
                 cv::Scalar(90, 90, 90), 1);

        const int textX = 8;
        const int textY = overlay.rows + 18;
        const int maxTextWidth = canvas.cols - 2 * textX;
        putFittedText(canvas, textUpper.str(), textX, textY, maxTextWidth, 0.45, yellow);
        putFittedText(canvas, textLower.str(), textX, textY + lineHeight, maxTextWidth, 0.45, yellow);
        putFittedText(canvas, textSlope.str(), textX, textY + 2 * lineHeight, maxTextWidth, 0.45,
                      cv::Scalar(255, 255, 255));
        putFittedText(canvas, textGap.str(), textX, textY + 3 * lineHeight, maxTextWidth, 0.45,
                      cv::Scalar(255, 255, 255));

        // 9. 控制台输出完整结果
        std::cout << "图片: " << imagePath << " (" << cols << " x " << rows << ")" << std::endl;
        std::cout << "Canny 参数: low = 40, high = 120；边缘像素数: " << cv::countNonZero(edges) << std::endl;
        std::cout << "上边缘点: " << upperPoints.size() << " 个，剔除异常后 " << upperInliers.size() << " 个" << std::endl;
        std::cout << "下边缘点: " << lowerPoints.size() << " 个，剔除异常后 " << lowerInliers.size() << " 个" << std::endl;
        std::cout << "单独最小二乘拟合:" << std::endl;
        std::cout << "  upper: y = " << upperFit.k << "x + (" << upperFit.b << ")" << std::endl;
        std::cout << "  lower: y = " << lowerFit.k << "x + (" << lowerFit.b << ")" << std::endl;
        std::cout << "平行约束最小二乘拟合（最终结果）:" << std::endl;
        std::cout << "  upper: y = " << k << "x + (" << bUpper << ")" << std::endl;
        std::cout << "  lower: y = " << k << "x + (" << bLower << ")" << std::endl;
        std::cout << "  斜率 k = " << k << "，倾角 = " << std::atan(k) * 180.0 / CV_PI << " 度，"
                  << "两平行线垂直间距 = " << distance << " 像素" << std::endl;
        std::cout << "显示尺寸: " << displaySize.width << " x " << displaySize.height
                  << "（原图 x" << scale << " 等比放大，宽高比 "
                  << static_cast<double>(displaySize.width) / displaySize.height
                  << " 与原图 " << static_cast<double>(cols) / rows << " 一致）" << std::endl;

        // 10. 两个窗口：都用 WINDOW_AUTOSIZE，窗口按图像 1:1 像素显示。
        //     WINDOW_NORMAL 会把图像拉伸铺满窗口，窗口尺寸一旦与原图比例不同就会导致图像变形，
        //     这里改用 AUTOSIZE，保证屏幕上看到的宽高比与原图一致。
        cv::namedWindow("LZ03_1 - Canny Edge", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ03_1 - Fitted Lines", cv::WINDOW_AUTOSIZE);
        cv::imshow("LZ03_1 - Canny Edge", edgeView);
        cv::imshow("LZ03_1 - Fitted Lines", canvas);
        std::cout << "在任意图像窗口中按键盘键退出。" << std::endl;
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
    catch (const cv::Exception& error)
    {
        std::cerr << "OpenCV 错误: " << error.what() << std::endl;
        return 1;
    }

    return 0;
}