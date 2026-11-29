// 作业：书本角度校正（book.png）
// 处理流程：
//   1) 颜色分割：书本封面是蓝色、背景是暖色（R > B），用 HSV 蓝色范围 + B > R 两个判据
//      把书本从背景中分离出来，得到书本掩膜
//   2) 形态学去噪后取最大连通域，用 minAreaRect 求最小外接旋转矩形，
//      既得到书本的位置，也得到书本的倾斜角度
//   3) 比较矩形的两条边，较长的一边是书脊方向，把它摆成竖直方向（书本竖立）
//   4) 用仿射变换（getRotationMatrix2D + 平移）把书本转正并裁剪到书本大小

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[])
{
    const std::string imagePath = (argc > 1) ? argv[1] : "book.png";

    try
    {
        cv::Mat src = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (src.empty())
        {
            std::cerr << "无法读取图片: " << imagePath << std::endl;
            std::cerr << "请检查图片路径和当前工作目录。" << std::endl;
            return 1;
        }

        // ---------- 1. 用颜色把书本和背景分开 ----------
        // 书本封面是蓝色，在 HSV 中蓝色位于色相 85~135（OpenCV 色相范围为 0~180）
        cv::Mat hsv;
        cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

        cv::Mat blueMask;
        cv::inRange(hsv, cv::Scalar(85, 30, 40), cv::Scalar(135, 255, 255), blueMask);

        // 蓝色面上有淡蓝的高光（饱和度很低），HSV 判据会漏掉，用另一个判据补上：
        // 蓝色物体满足 B > R，而暖色背景满足 R > B，因此 B - R 大于阈值即属于书本。
        std::vector<cv::Mat> channels;
        cv::split(src, channels);
        cv::Mat blueExcess;
        cv::subtract(channels[0], channels[2], blueExcess);           // B - R，负数被截断为 0
        cv::Mat blueByDifference;
        cv::threshold(blueExcess, blueByDifference, 8, 255, cv::THRESH_BINARY);
        cv::bitwise_or(blueMask, blueByDifference, blueMask);

        // 形态学闭运算填补书面上被高光打断的小洞，开运算去掉背景里的零星彩色噪点
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
        cv::morphologyEx(blueMask, blueMask, cv::MORPH_CLOSE, kernel);
        cv::morphologyEx(blueMask, blueMask, cv::MORPH_OPEN, kernel);

        // ---------- 2. 找书本并求倾斜角度 ----------
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(blueMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty())
        {
            std::cerr << "未分割出书本区域，请检查颜色阈值。" << std::endl;
            return 1;
        }

        size_t largest = 0;
        for (size_t i = 1; i < contours.size(); ++i)
        {
            if (cv::contourArea(contours[i]) > cv::contourArea(contours[largest]))
                largest = i;
        }

        const cv::RotatedRect box = cv::minAreaRect(contours[largest]);
        cv::Point2f corners[4];
        box.points(corners);

        std::cout << "图片: " << imagePath << " (" << src.cols << " x " << src.rows << ")" << std::endl;
        std::cout << "书本掩膜面积: " << cv::contourArea(contours[largest]) << " 像素" << std::endl;
        std::cout << "最小外接旋转矩形: 中心=(" << box.center.x << ", " << box.center.y
                  << ") 尺寸=(" << box.size.width << " x " << box.size.height
                  << ") 角度=" << box.angle << " 度" << std::endl;

        // ---------- 3. 确定需要旋转的角度 ----------
        // 矩形的四条边中，较长的一组是书本的长边（书脊方向），校正后应竖直。
        const double side01 = cv::norm(corners[1] - corners[0]);
        const double side12 = cv::norm(corners[2] - corners[1]);

        cv::Point2f longStart = corners[0];
        cv::Point2f longEnd = corners[1];
        if (side12 > side01)
        {
            longStart = corners[1];
            longEnd = corners[2];
        }

        // 长边方向角；轴方向只需在 0~180 度范围内考虑（一条直线两个方向等价）
        double axisAngle = std::atan2(longEnd.y - longStart.y, longEnd.x - longStart.x) * 180.0 / CV_PI;
        axisAngle = std::fmod(axisAngle + 180.0, 180.0);
        const double rotation = 90.0 - axisAngle;   // 把长边从 axisAngle 转到 90 度（竖直）

        std::cout << "书本长边方向角: " << axisAngle << " 度，需旋转 " << rotation
                  << " 度即可竖直" << std::endl;

        // ---------- 4. 仿射变换：旋转 + 平移裁剪 ----------
        // getRotationMatrix2D 的像素映射会把图形按 -angle 旋转，因此这里传入 -rotation
        cv::Mat rotationMatrix = cv::getRotationMatrix2D(box.center, -rotation, 1.0);

        // 把 4 个角点变换到旋转后的坐标系，求出包围盒，用于裁剪和确定输出尺寸
        std::vector<cv::Point2d> boxPoints;
        for (int i = 0; i < 4; ++i)
            boxPoints.push_back(cv::Point2d(corners[i].x, corners[i].y));

        std::vector<cv::Point2d> rotatedPoints;
        cv::transform(boxPoints, rotatedPoints, rotationMatrix);   // 2x3 仿射矩阵作用于点集

        double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
        for (size_t i = 0; i < rotatedPoints.size(); ++i)
        {
            minX = std::min(minX, rotatedPoints[i].x);
            maxX = std::max(maxX, rotatedPoints[i].x);
            minY = std::min(minY, rotatedPoints[i].y);
            maxY = std::max(maxY, rotatedPoints[i].y);
        }

        const int outWidth = std::max(1, cvRound(maxX - minX));
        const int outHeight = std::max(1, cvRound(maxY - minY));

        // 平移：让旋转后的书本包围盒左上角落到输出图像原点，
        // 平移量直接加到仿射矩阵的最后一列，等价于左乘平移矩阵 T * M
        cv::Mat affine = rotationMatrix.clone();
        affine.at<double>(0, 2) += -minX;
        affine.at<double>(1, 2) += -minY;

        std::cout << "仿射变换矩阵（旋转 + 平移）:" << std::endl << affine << std::endl;
        std::cout << "校正后尺寸: " << outWidth << " x " << outHeight << std::endl;

        cv::Mat corrected;
        cv::warpAffine(src, corrected, affine, cv::Size(outWidth, outHeight),
                       cv::INTER_LINEAR, cv::BORDER_REPLICATE);

        // ---------- 5. 显示 ----------
        // 原图上画出检测到的书本矩形，验证分割是否准确
        cv::Mat detected = src.clone();
        const std::vector<cv::Point> quad = {
            cv::Point(cvRound(corners[0].x), cvRound(corners[0].y)),
            cv::Point(cvRound(corners[1].x), cvRound(corners[1].y)),
            cv::Point(cvRound(corners[2].x), cvRound(corners[2].y)),
            cv::Point(cvRound(corners[3].x), cvRound(corners[3].y))
        };
        const std::vector<std::vector<cv::Point>> quadList(1, quad);
        cv::polylines(detected, quadList, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        for (size_t i = 0; i < quad.size(); ++i)
            cv::circle(detected, quad[i], 4, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);

        cv::namedWindow("LZ03_4 - Blue Mask", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ03_4 - Detected", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("LZ03_4 - Corrected", cv::WINDOW_AUTOSIZE);
        cv::imshow("LZ03_4 - Blue Mask", blueMask);
        cv::imshow("LZ03_4 - Detected", detected);
        cv::imshow("LZ03_4 - Corrected", corrected);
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