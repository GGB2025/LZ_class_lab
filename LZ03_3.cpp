// 作业：图片校正（lady.png）
// 处理流程：
//   1) 灰度化 + 高斯平滑 + Canny 边缘检测，找到倾斜照片的边界
//   2) HoughLinesP 提取直线段，按方向分成“近水平”和“近垂直”两组，
//      各自取中位斜率作为公共斜率，再按截距取出最外侧的 4 条边（上、下、左、右）
//   3) 相邻两条边求交点，得到照片的 4 个角点
//   4) 用 getAffineTransform 构造仿射变换（旋转校正 + 平移裁剪），
//      warpAffine 输出摆正的图像

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 一条检测到的直线段，附带它的斜率信息
struct Segment
{
    cv::Point2d p1;
    cv::Point2d p2;
    double length = 0.0;
    double slope = 0.0;      // 近水平线：dy/dx；近垂直线：dx/dy
    bool horizontal = true;  // true = 近水平，false = 近垂直
};

double median(std::vector<double> values)
{
    if (values.empty())
        return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return (n % 2 == 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

// 用中点在整幅图像上的坐标做排序键，避免端点顺序带来的影响
double sortKey(const Segment& s, double meanSlope)
{
    const double mx = 0.5 * (s.p1.x + s.p2.x);
    const double my = 0.5 * (s.p1.y + s.p2.y);
    return s.horizontal ? (my - meanSlope * mx)     // y = kx + b 的截距 b
                        : (mx - meanSlope * my);    // x = my + c 的截距 c
}

// 近水平线 y = kx + b 与近垂直线 x = m*y + c 的交点
bool intersect(double k, double b, double m, double c, cv::Point2d& cross)
{
    const double denominator = 1.0 - k * m;
    if (std::fabs(denominator) < 1e-9)
        return false;
    cross.y = (k * c + b) / denominator;
    cross.x = m * cross.y + c;
    return true;
}

int main(int argc, char* argv[])
{
    const std::string imagePath = (argc > 1) ? argv[1] : "lady.png";

    try
    {
        cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (src.empty())
        {
            std::cerr << "无法读取图片: " << imagePath << std::endl;
            std::cerr << "请检查图片路径和当前工作目录。" << std::endl;
            return 1;
        }

        // ---------- 1. 边缘检测 ----------
        cv::Mat gray;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        cv::Mat blurred;
        cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);

        cv::Mat edges;
        cv::Canny(blurred, edges, 50, 150);

        std::cout << "图片: " << imagePath << " (" << src.cols << " x " << src.rows << ")" << std::endl;
        std::cout << "Canny(50, 150) 边缘像素: " << cv::countNonZero(edges) << std::endl;

        // ---------- 2. Hough 直线检测 ----------
        std::vector<cv::Vec4i> lines;
        cv::HoughLinesP(edges, lines, 1.0, CV_PI / 720.0,
                        60,    // 累加器阈值
                        100,   // 线段最短长度
                        10);   // 同一直线上允许的最大间断

        std::vector<Segment> horizontalSegments;
        std::vector<Segment> verticalSegments;
        for (size_t i = 0; i < lines.size(); ++i)
        {
            Segment s;
            s.p1 = cv::Point2d(lines[i][0], lines[i][1]);
            s.p2 = cv::Point2d(lines[i][2], lines[i][3]);

            const double dx = s.p2.x - s.p1.x;
            const double dy = s.p2.y - s.p1.y;
            if (std::fabs(dx) < 1e-6 && std::fabs(dy) < 1e-6)
                continue;

            s.length = std::hypot(dx, dy);
            if (std::fabs(dx) >= std::fabs(dy))
            {
                s.horizontal = true;
                s.slope = dy / dx;          // 斜率 k
                horizontalSegments.push_back(s);
            }
            else
            {
                s.horizontal = false;
                s.slope = dx / dy;          // 倒数斜率 m
                verticalSegments.push_back(s);
            }
        }

        if (horizontalSegments.size() < 2 || verticalSegments.size() < 2)
        {
            std::cerr << "直线段数量不足，无法定位照片边界。" << std::endl;
            return 1;
        }

        // 两组各自取中位斜率作为公共斜率（同一方向上照片的两条边互相平行）
        std::vector<double> slopeH;
        std::vector<double> slopeV;
        for (size_t i = 0; i < horizontalSegments.size(); ++i)
            slopeH.push_back(horizontalSegments[i].slope);
        for (size_t i = 0; i < verticalSegments.size(); ++i)
            slopeV.push_back(verticalSegments[i].slope);

        const double k = median(slopeH);   // 近水平线 y = k*x + b
        const double m = median(slopeV);   // 近垂直线 x = m*y + c

        // 只保留“方向与公共斜率接近”且“足够长”的线段：
        // 这样图像本身的边框（水平/垂直 0 度）以及照片内部的斜向轮廓都会被排除。
        const double slopeTolerance = 0.06;   // 约 3.4 度
        const double minLength = std::max(150.0, 0.15 * std::min(src.cols, src.rows));

        std::vector<Segment> bordersH;
        std::vector<Segment> bordersV;
        for (size_t i = 0; i < horizontalSegments.size(); ++i)
        {
            if (std::fabs(horizontalSegments[i].slope - k) <= slopeTolerance &&
                horizontalSegments[i].length >= minLength)
                bordersH.push_back(horizontalSegments[i]);
        }
        for (size_t i = 0; i < verticalSegments.size(); ++i)
        {
            if (std::fabs(verticalSegments[i].slope - m) <= slopeTolerance &&
                verticalSegments[i].length >= minLength)
                bordersV.push_back(verticalSegments[i]);
        }

        if (bordersH.size() < 2 || bordersV.size() < 2)
        {
            std::cerr << "未能找到照片的四条边界，请检查图片或调整 Hough 参数。" << std::endl;
            return 1;
        }

        // 按截距取出最外侧的 4 条边：截距最小的水平线是上边，最大的是下边；垂直线同理
        double bTop = 1e18, bBottom = -1e18, cLeft = 1e18, cRight = -1e18;
        for (size_t i = 0; i < bordersH.size(); ++i)
        {
            const double b = sortKey(bordersH[i], k);
            bTop = std::min(bTop, b);
            bBottom = std::max(bBottom, b);
        }
        for (size_t i = 0; i < bordersV.size(); ++i)
        {
            const double c = sortKey(bordersV[i], m);
            cLeft = std::min(cLeft, c);
            cRight = std::max(cRight, c);
        }

        // ---------- 3. 求 4 个角点 ----------
        cv::Point2d topLeft, topRight, bottomRight, bottomLeft;
        if (!intersect(k, bTop, m, cLeft, topLeft) ||
            !intersect(k, bTop, m, cRight, topRight) ||
            !intersect(k, bBottom, m, cRight, bottomRight) ||
            !intersect(k, bBottom, m, cLeft, bottomLeft))
        {
            std::cerr << "边界线近似平行，无法求交点。" << std::endl;
            return 1;
        }

        // 旋转角：上边方向与水平方向的夹角
        const double angle = std::atan2(topRight.y - topLeft.y, topRight.x - topLeft.x) * 180.0 / CV_PI;
        const int outWidth = cvRound(std::hypot(topRight.x - topLeft.x, topRight.y - topLeft.y));
        const int outHeight = cvRound(std::hypot(bottomLeft.x - topLeft.x, bottomLeft.y - topLeft.y));

        std::cout << "检测到的倾斜角: " << angle << " 度" << std::endl;
        std::cout << "四个角点: TL=(" << topLeft.x << ", " << topLeft.y << ")  TR=("
                  << topRight.x << ", " << topRight.y << ")" << std::endl;
        std::cout << "          BL=(" << bottomLeft.x << ", " << bottomLeft.y << ")  BR=("
                  << bottomRight.x << ", " << bottomRight.y << ")" << std::endl;
        std::cout << "校正后尺寸: " << outWidth << " x " << outHeight << std::endl;

        // ---------- 4. 仿射变换 ----------
        // 用 3 组对应点确定仿射矩阵：左上、右上、左下 -> 目标矩形
        // 变换同时完成“旋转校正”和“平移裁剪”，输出图就是摆正后的照片
        std::vector<cv::Point2f> srcPoints;
        srcPoints.push_back(cv::Point2f(static_cast<float>(topLeft.x), static_cast<float>(topLeft.y)));
        srcPoints.push_back(cv::Point2f(static_cast<float>(topRight.x), static_cast<float>(topRight.y)));
        srcPoints.push_back(cv::Point2f(static_cast<float>(bottomLeft.x), static_cast<float>(bottomLeft.y)));

        std::vector<cv::Point2f> dstPoints;
        dstPoints.push_back(cv::Point2f(0.0f, 0.0f));
        dstPoints.push_back(cv::Point2f(static_cast<float>(outWidth - 1), 0.0f));
        dstPoints.push_back(cv::Point2f(0.0f, static_cast<float>(outHeight - 1)));

        const cv::Mat affine = cv::getAffineTransform(srcPoints, dstPoints);
        std::cout << "仿射变换矩阵:" << std::endl << affine << std::endl;

        cv::Mat corrected;
        cv::warpAffine(src, corrected, affine, cv::Size(outWidth, outHeight),
                       cv::INTER_LINEAR, cv::BORDER_REPLICATE);

        // ---------- 5. 显示 ----------
        // 在原图上画出检测到的边界四边行，便于核对定位是否正确
        cv::Mat detected = src.clone();
        const std::vector<cv::Point> quad = {
            cv::Point(cvRound(topLeft.x), cvRound(topLeft.y)),
            cv::Point(cvRound(topRight.x), cvRound(topRight.y)),
            cv::Point(cvRound(bottomRight.x), cvRound(bottomRight.y)),
            cv::Point(cvRound(bottomLeft.x), cvRound(bottomLeft.y))
        };
        const std::vector<std::vector<cv::Point>> quadList(1, quad);
        cv::polylines(detected, quadList, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        for (size_t i = 0; i < quad.size(); ++i)
            cv::circle(detected, quad[i], 4, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);

        cv::namedWindow("LZ03_3 - Edges", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ03_3 - Detected", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ03_3 - Corrected", cv::WINDOW_AUTOSIZE);
        cv::imshow("LZ03_3 - Edges", edges);
        cv::imshow("LZ03_3 - Detected", detected);
        cv::imshow("LZ03_3 - Corrected", corrected);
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