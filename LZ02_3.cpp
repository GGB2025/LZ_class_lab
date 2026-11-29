// 作业：识别并统计 hole.png 中“完整”的圆孔数量
// 处理流程：灰度化 -> 高斯平滑 -> HoughCircles 检测圆
//           -> 剔除不完整的圆（超出图像边界/半径异常）-> 灰度对比度校验真伪 -> 计数并标注
// “完整”的判据：圆的圆周全部落在图像内部，没有被子图像边界切断。

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

// 按圆心从上到下、从左到右排序，保证每次运行的编号顺序一致
bool compareByPosition(const cv::Vec3f& a, const cv::Vec3f& b)
{
    const int rowA = static_cast<int>(a[1]) / 40;
    const int rowB = static_cast<int>(b[1]) / 40;
    if (rowA != rowB)
        return rowA < rowB;
    return a[0] < b[0];
}

// 孔内比孔外的金属表面暗，用“内部平均灰度”与“外环平均灰度”的差值做真假孔判别：
// 内部取 0.75 倍半径的圆，外环取 1.15~1.50 倍半径的圆环。
double holeContrast(const cv::Mat& gray, const cv::Point& center, int radius)
{
    cv::Mat innerMask(gray.size(), CV_8UC1, cv::Scalar(0));
    cv::Mat ringMask(gray.size(), CV_8UC1, cv::Scalar(0));

    const int innerRadius = std::max(1, cvRound(radius * 0.75));
    const int ringInner = cvRound(radius * 1.15);
    const int ringOuter = cvRound(radius * 1.50);

    cv::circle(innerMask, center, innerRadius, cv::Scalar(255), -1);
    cv::circle(ringMask, center, ringOuter, cv::Scalar(255), -1);
    cv::circle(ringMask, center, ringInner, cv::Scalar(0), -1);

    const double innerMean = cv::mean(gray, innerMask)[0];
    const double ringMean = cv::mean(gray, ringMask)[0];
    return ringMean - innerMean;   // 差值越大越像“暗孔”
}

int main(int argc, char* argv[])
{
    // 默认读取 hole.png，也可以在命令行传入其它图片路径
    const std::string imagePath = (argc > 1) ? argv[1] : "hole.png";

    try
    {
        cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (src.empty())
        {
            std::cerr << "无法读取图片: " << imagePath << std::endl;
            std::cerr << "请检查图片路径和当前工作目录。" << std::endl;
            return 1;
        }

        // 1. 转灰度图：圆孔检测只需要明暗（边缘）信息
        cv::Mat gray;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

        // 2. 高斯平滑：孔口边缘存在噪声和表面纹理，平滑后 Hough 投票更稳定
        cv::Mat blurred;
        cv::GaussianBlur(gray, blurred, cv::Size(9, 9), 2.0);

        // 3. HoughCircles 检测圆：
        //    HOUGH_GRADIENT 内部会对图像做 Sobel 求梯度并投票，
        //    param2 越小检出的圆越多（越宽松），越大越严格；
        //    这里限定半径范围 15~60，正好覆盖图中两种孔径（约 24 与 43 像素）。
        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(blurred, circles, cv::HOUGH_GRADIENT,
                         1.0,    // dp：累加器分辨率与图像分辨率之比
                         45.0,   // minDist：两个圆心之间的最小距离，避免同心重复
                         100.0,  // param1：Canny 高阈值
                         25.0,   // param2：圆心累加阈值
                         15,     // minRadius：最小半径
                         60);    // maxRadius：最大半径

        // 4. 只保留“完整”的圆：
        //    - 整个圆（含半径）必须完全位于图像内部，否则是被边界切断的残缺孔；
        //    - 半径再做一次范围检查，剔除偶然的误检；
        //    - 孔内应比孔外金属表面明显更暗（灰度差 >= 30），排除表面明暗渐变的误检。
        const int border = 0;
        const double minContrast = 30.0;
        std::vector<cv::Vec3f> completeCircles;
        for (size_t i = 0; i < circles.size(); ++i)
        {
            const float cx = circles[i][0];
            const float cy = circles[i][1];
            const float r = circles[i][2];

            if (r < 15.0f || r > 60.0f)
                continue;
            if (cx - r < border || cy - r < border ||
                cx + r > src.cols - 1 - border || cy + r > src.rows - 1 - border)
                continue;

            const cv::Point center(cvRound(cx), cvRound(cy));
            if (holeContrast(gray, center, cvRound(r)) < minContrast)
                continue;

            completeCircles.push_back(circles[i]);
        }

        std::sort(completeCircles.begin(), completeCircles.end(), compareByPosition);

        // 5. 在结果图上绘制：绿色圆周、红色圆心、蓝色编号
        cv::Mat result = src.clone();
        for (size_t i = 0; i < completeCircles.size(); ++i)
        {
            const cv::Point center(cvRound(completeCircles[i][0]), cvRound(completeCircles[i][1]));
            const int radius = cvRound(completeCircles[i][2]);

            cv::circle(result, center, radius, cv::Scalar(0, 255, 0), 2);
            cv::circle(result, center, 3, cv::Scalar(0, 0, 255), -1);

            const std::string label = std::to_string(i + 1);
            cv::putText(result, label, center + cv::Point(-8, -radius - 8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 0, 0), 2);
        }

        // 6. 在结果图左上角显示总数
        const std::string summary = "complete holes: " + std::to_string(completeCircles.size());
        cv::putText(result, summary, cv::Point(12, 32),
                    cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 0, 255), 2);

        std::cout << "图片: " << imagePath << " (" << src.cols << " x " << src.rows << ")" << std::endl;
        std::cout << "Hough 检测到的圆: " << circles.size()
                  << "，其中完整的圆孔: " << completeCircles.size() << std::endl;
        for (size_t i = 0; i < completeCircles.size(); ++i)
        {
            std::cout << "  圆孔 " << (i + 1)
                      << ": 圆心=(" << cvRound(completeCircles[i][0]) << ", " << cvRound(completeCircles[i][1])
                      << ") 半径=" << cvRound(completeCircles[i][2]) << std::endl;
        }

        // 7. 显示原图与检测结果，按任意键退出
        // 用 WINDOW_AUTOSIZE 按图像 1:1 像素显示，避免窗口被拉伸导致比例失调
        cv::namedWindow("LZ2_3 - Original", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ2_3 - Result", cv::WINDOW_AUTOSIZE);
        cv::imshow("LZ2_3 - Original", src);
        cv::imshow("LZ2_3 - Result", result);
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