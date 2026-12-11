// ============================================================================
//  LZ04_1：实现 gamma（伽马）矫正 —— 逐像素法与查表法
// ----------------------------------------------------------------------------
//  课堂练习 1 的要求：
//    (1) 遍历所有像素，对每个像素做如下运算：
//          1. 像素值归一化到 [0,1] 之间        ->  Input  = 像素值 / 255.0
//          2. Output = Input ^ gamma           ->  幂运算
//          3. Intensity = Output * 255         ->  再放大回 [0,255]
//    (2) 查表法：建立长度 256 的查询表 Lut，遍历 [0,255]：
//          1. 下标值归一化到 [0,1] 之间        ->  Input  = i / 255.0
//          2. Output = Input ^ gamma
//          3. Lut[i] = Output * 255
//        然后遍历所有像素，把像素值当作下标，直接从 Lut 里读出变换后的值。
//
//  两种写法在数学上完全等价，区别只在“幂运算做了多少次”：
//    逐像素法：宽 * 高 * 3 次 pow()（dark_text.jpg 是 1281*720*3 ≈ 277 万次）
//    查表法  ：固定 256 次 pow()，之后每个像素只做一次数组下标访问
//  所以工程上都用查表法，本程序把两种都写出来，并验证结果逐位相同。
//
//  关于 gamma 取值：
//    gamma < 1：低灰度区间被拉伸  -> 暗部变亮（本程序取 0.45 演示“提亮”）
//    gamma = 1：Output == Input    -> 图像不变
//    gamma > 1：低灰度区间被压缩  -> 暗部更暗（本程序取 2.2 演示“压暗”）
//
//  本程序与练习 2、练习 3 使用同一张图 dark_text.jpg（1281x720）：
//  它曝光严重不足，全图灰度均值只有 16 左右，最适合演示 gamma 的效果——
//    gamma = 0.45 提亮后，暗部细节（包括墙面上的字）会浮出来；
//    gamma = 2.2  压暗后，画面几乎全黑。
//
//  运行：在项目根目录运行 build\Debug\LZ04_1.exe（或 VS Code 里 F5），
//        程序按相对路径读取项目根目录下的 dark_text.jpg
// ============================================================================

#include <opencv2/opencv.hpp>   // OpenCV 总头文件：Mat、imread、imshow、LUT 等
#include <opencv2/core/utils/logger.hpp>   // cv::utils::logging::setLogLevel，用于关闭 OpenCV 日志
#include <cmath>                // std::pow
#include <iostream>             // 控制台输出（打印耗时、查表值）
#include <iomanip>              // std::fixed / std::setprecision，控制小数位数

#ifdef _WIN32
#define NOMINMAX                // 防止 windows.h 定义 min/max 宏，和 std::min/max 冲突
#include <windows.h>            // SetConsoleOutputCP，用于让控制台正确显示中文
#endif

using namespace cv;             // 省去 cv:: 前缀
using namespace std;

// ----------------------------------------------------------------------------
// 逐像素法：对每一个像素的 B/G/R 三个通道，各做一次“归一化 -> 幂运算 -> 放大”
//   src   : 输入图像，必须是 8 位 3 通道（CV_8UC3），否则后面的 Vec3b 访问会出错
//   gamma : 伽马值，>0
//   返回  : 处理后的新图像，尺寸和类型与输入相同
// ----------------------------------------------------------------------------
Mat gammaByPixel(const Mat& src, double gamma)
{
    // 尺寸/类型不符合就直接抛异常，避免越界访问
    CV_Assert(src.type() == CV_8UC3);

    // 创建和原图同样大小、同样类型的空白图像，用来存放结果
    Mat dst(src.size(), src.type());

    // 外层循环：逐行扫描（y 是行号，范围 0 ~ rows-1）
    for (int y = 0; y < src.rows; ++y)
    {
        // 用 ptr<Vec3b>(y) 取出第 y 行的首地址，循环里就不用反复算行偏移，速度更快
        const Vec3b* pSrc = src.ptr<Vec3b>(y);   // Vec3b = 3 个 uchar，即 B、G、R
        Vec3b* pDst = dst.ptr<Vec3b>(y);

        // 内层循环：逐列扫描（x 是列号，范围 0 ~ cols-1）
        for (int x = 0; x < src.cols; ++x)
        {
            // 第 3 层循环：依次处理 B(0)、G(1)、R(2) 三个通道
            for (int c = 0; c < 3; ++c)
            {
                // 第 1 步：把 0~255 的灰度值归一化到 0.0~1.0
                double input = pSrc[x][c] / 255.0;

                // 第 2 步：做幂运算 Output = Input^gamma（浮点运算，耗时主要在这里）
                double output = std::pow(input, gamma);

                // 第 3 步：乘回 255，再用 cvRound 四舍五入、saturate_cast 截断到 0~255
                pDst[x][c] = saturate_cast<uchar>(cvRound(output * 255.0));
            }
        }
    }
    return dst;
}

// ----------------------------------------------------------------------------
// 建立 gamma 查找表：Mat(1, 256, CV_8UC1)，第 i 个元素就是“输入 i 应该变成多少”
//   查表法的核心就在这个函数：把 256 种可能的输入值提前算好
//   注意：Lut 的类型必须是 CV_8UC1（或 CV_8U 单通道），cv::LUT 才认
// ----------------------------------------------------------------------------
Mat buildGammaLut(double gamma)
{
    Mat lut(1, 256, CV_8UC1);           // 一行 256 列的查表数组

    // 遍历所有可能的输入灰度值 [0, 255]
    for (int i = 0; i < 256; ++i)
    {
        double input = i / 255.0;                       // 第 1 步：下标归一化到 [0,1]
        double output = std::pow(input, gamma);         // 第 2 步：Output = Input^gamma
        // 第 3 步：Lut[i] = Output * 255（四舍五入后写回 uchar）
        // 这里必须和 gammaByPixel 用同样的取整方式，两种方法的结果才会逐位相同
        lut.at<uchar>(0, i) = saturate_cast<uchar>(cvRound(output * 255.0));
    }
    return lut;
}

// ----------------------------------------------------------------------------
// 查表法（手写循环版）：遍历像素，把像素值当作下标去 Lut 里取值
//   这里刻意不用 cv::LUT，而是逐像素手写，方便看清“查表”到底做了什么
// ----------------------------------------------------------------------------
Mat gammaByLut(const Mat& src, const Mat& lut)
{
    CV_Assert(src.type() == CV_8UC3);
    CV_Assert(lut.type() == CV_8UC1 && lut.total() == 256);   // 查表数组必须正好 256 个

    Mat dst(src.size(), src.type());
    for (int y = 0; y < src.rows; ++y)
    {
        const Vec3b* pSrc = src.ptr<Vec3b>(y);
        Vec3b* pDst = dst.ptr<Vec3b>(y);
        for (int x = 0; x < src.cols; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                // 唯一的一条有效操作：拿像素值当数组下标，直接读出结果，没有任何幂运算
                pDst[x][c] = lut.at<uchar>(0, pSrc[x][c]);
            }
        }
    }
    return dst;
}

// ----------------------------------------------------------------------------
// 查表法（OpenCV 官方实现）：cv::LUT 内部做了针对连续内存的优化，实际工程用它
//   参数顺序：LUT(输入图像, 256x1 的查找表, 输出图像)
// ----------------------------------------------------------------------------
Mat gammaByCvLut(const Mat& src, const Mat& lut)
{
    Mat dst;
    cv::LUT(src, lut, dst);
    return dst;
}

// ----------------------------------------------------------------------------
// 辅助函数：求两幅图逐像素的最大绝对差，用来证明“逐像素法 == 查表法”
// ----------------------------------------------------------------------------
double maxAbsDiff(const Mat& a, const Mat& b)
{
    CV_Assert(a.size() == b.size() && a.type() == b.type());

    Mat diff;                       // 存放逐像素差值的绝对值
    absdiff(a, b, diff);            // OpenCV 的 absdiff：dst = |a - b|

    double minVal = 0.0, maxVal = 0.0;
    minMaxLoc(diff, &minVal, &maxVal);   // 找出最大差值
    return maxVal;
}

int main()
{
#ifdef _WIN32
    // 控制台默认是 GBK 编码，源码里的中文是按 UTF-8 编译进来的，
    // 这里把输出代码页切成 UTF-8，中文才不会变成乱码
    SetConsoleOutputCP(CP_UTF8);
#endif
    // 把 OpenCV 日志级别设成 WARNING，关掉 INFO 级（并行后端探测之类的信息），
    // 让控制台只留下本程序自己打印的、和作业相关的内容
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_WARNING);

    // ---------------------------------------------------------------- 读入图像
    // imread 默认按彩色三通道读入；文件不存在时返回空 Mat
    Mat src = imread("dark_text.jpg");
    if (src.empty())
    {
        cout << "无法读取 dark_text.jpg：请把图片放到程序的工作目录（在 VS Code 里 F5 运行时就是项目根目录）。" << endl;
        return -1;
    }
    cout << "图像尺寸: " << src.cols << " x " << src.rows
        << "，通道数: " << src.channels() << endl;

    // 先看一眼这张图有多暗：灰度均值只有十几，绝大部分像素挤在 0~31 之间，
    // 所以下面用 gamma < 1 把暗部拉开，对比会非常明显
    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    Scalar grayMean, grayStd;
    meanStdDev(gray, grayMean, grayStd);
    cout << "全图灰度均值 = " << fixed << setprecision(2) << grayMean[0]
        << "（非常暗，是典型的曝光不足图像）" << endl;

    // ------------------------------------------------------ 两个演示用的 gamma 值
    const double gammaBright = 0.45;   // <1：提亮暗部（这张图用 0.45 已经能看清墙上的字）
    const double gammaDark = 2.2;     // >1：压暗暗部（也是显示器的标准 gamma）

    // OpenCV 计时：getTickCount() 返回当前“滴答数”，除以频率就是秒
    const double freq = getTickFrequency();

    // ---------------------------------------------- 方法一：逐像素法（gamma=0.45）
    double t0 = static_cast<double>(getTickCount());
    Mat imgPixel = gammaByPixel(src, gammaBright);
    double tPixel = (static_cast<double>(getTickCount()) - t0) / freq;

    // ---------------------------------------------- 方法二：查表法（gamma=0.45）
    t0 = static_cast<double>(getTickCount());
    Mat lutBright = buildGammaLut(gammaBright);   // 先建表（256 次幂运算）
    Mat imgLut = gammaByLut(src, lutBright);      // 再查表
    Mat imgCvLut = gammaByCvLut(src, lutBright);  // OpenCV 的 LUT 实现
    double tLut = (static_cast<double>(getTickCount()) - t0) / freq;

    // ---------------------------------------------- 查表法再做一个压暗的例子（gamma=2.2）
    Mat imgDark = gammaByCvLut(src, buildGammaLut(gammaDark));

    // ---------------------------------------------------------------- 结果校验
    // 三个结果应该完全一样：逐像素法、手写查表法、cv::LUT
    cout << fixed << setprecision(3);
    cout << "\n[等价性校验] 三种实现的最大逐像素差异：" << endl;
    cout << "  逐像素 vs 手写查表 : " << maxAbsDiff(imgPixel, imgLut) << endl;
    cout << "  逐像素 vs cv::LUT  : " << maxAbsDiff(imgPixel, imgCvLut) << endl;

    // ---------------------------------------------------------------- 性能对比
    cout << "\n[耗时对比] 同一幅 " << src.cols << "x" << src.rows << " 彩色图：" << endl;
    cout << "  逐像素法(每个像素都 pow) : " << tPixel * 1000.0 << " ms" << endl;
    cout << "  查表法  (只 pow 256 次)  : " << tLut * 1000.0 << " ms" << endl;
    if (tLut > 0.0)
        cout << "  查表法大约快 " << tPixel / tLut << " 倍（Release 版里 pow 的占比更高，差距会更明显）" << endl;

    // -------------------------------------------------- 打印 gamma=0.45 的部分查表值
    // 直观感受“暗部被拉伸、亮部变化不大”这一点：
    // 输入 32 变成 100，输入 128 变成 187，输入 255 仍然是 255（亮部几乎不动）
    cout << "\n[查表值示例] gamma = " << gammaBright << endl;
    cout << "  输入:";
    for (int v = 0; v <= 255; v += 32) cout << setw(5) << v;
    cout << "\n  输出:";
    for (int v = 0; v <= 255; v += 32) cout << setw(5) << static_cast<int>(lutBright.at<uchar>(0, v));
    cout << endl;

    // ---------------------------------------------------------------- 显示结果
    // 四个窗口：原图、逐像素提亮、查表提亮（应与上一张完全相同）、查表压暗
    imshow("LZ04_1 original", src);
    imshow("LZ04_1 gamma=0.45 by pixel loop", imgPixel);
    imshow("LZ04_1 gamma=0.45 by LUT", imgLut);
    imshow("LZ04_1 gamma=2.2 by LUT (darker)", imgDark);

    // 无限等待按键，防止窗口一闪而过；按任意键结束
    waitKey(0);
    return 0;
}
