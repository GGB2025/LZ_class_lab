// ============================================================================
//  LZ04_2：对 3 通道彩色图像做直方图均衡
// ----------------------------------------------------------------------------
//  课堂练习 2 的要求：
//    调用直方图均衡函数作均衡处理。OpenCV 的原函数只能对单通道图像做
//    直方图均衡，要求实现可以对 3 通道图像进行直方图均衡。
//
//  OpenCV 原函数：  equalizeHist(srcMat, dstMat);
//    注释里写得很清楚：
//      //0. 输入图像，类型是 8 位单通道   -> CV_8UC1，否则直接报错
//      //1. 输出图像，与输入同样尺寸同样类型
//
//  所以对彩色图有三种常见做法，本程序实现了后两种并对比效果：
//    方法 A：先转灰度 -> 均衡 -> 显示（信息保住了，但丢了颜色，这里只用于对比）
//    方法 B：split 拆成 B/G/R 三个单通道 -> 各自 equalizeHist -> merge 合并
//            （每个通道的灰度分布都被拉平了，颜色比例被改变，容易偏色）
//    方法 C：转 HSV，只对 V（亮度）做均衡，H/S 不动，再转回 BGR
//            （颜色基本不变、亮度对比度增强，视觉效果最自然，工程上常用）
//
//  直方图均衡的原理（为什么要“拆开”）：
//    均衡的映射函数 cdf(k) = Σ(count[i], i<=k) / 总像素数，
//    它只对“单通道 0~255 的灰度分布”有定义，彩色像素是 3 个分量，
//    没有统一的“灰度分布”，所以必须先拆通道（或先换到亮的、色分离的空间）。
//
//  本程序与练习 1、练习 3 使用同一张图 dark_text.jpg：它曝光严重不足（灰度均值
//  只有 16 左右，大多数像素挤在 0~31），所以均衡后提亮效果会非常夸张，同时
//  JPEG 压缩噪声也会被一起放大——这正是直方图均衡的典型副作用。
// ============================================================================

#include <opencv2/opencv.hpp>   // Mat、split/merge、equalizeHist、cvtColor、calcHist 等
#include <opencv2/core/utils/logger.hpp>   // cv::utils::logging::setLogLevel，用于关闭 OpenCV 日志
#include <cmath>                // std::sqrt，画直方图时压缩纵轴用
#include <iostream>             // 控制台打印
#include <iomanip>              // 数值格式
#include <vector>               // std::vector<Mat>，split/merge 要用

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>            // SetConsoleOutputCP，用于让控制台正确显示中文
#endif

using namespace cv;
using namespace std;

// ----------------------------------------------------------------------------
// 方法 B：按 B/G/R 三个通道分别做直方图均衡，再合并
//   src : 8 位 3 通道彩色图
//   返回: 同样尺寸、同样类型的彩色图
// ----------------------------------------------------------------------------
Mat equalizePerChannel(const Mat& src)
{
    CV_Assert(src.type() == CV_8UC3);

    // split 把 3 通道图像拆成 3 个单通道 Mat，通道顺序仍是 B、G、R
    vector<Mat> channels;
    split(src, channels);

    // 对每个单通道分别调用 equalizeHist
    // 这一步就是“绕过原函数只能处理单通道的限制”的关键
    for (size_t i = 0; i < channels.size(); ++i)
    {
        Mat equalized;
        equalizeHist(channels[i], equalized);   // 输入 8UC1，输出同样 8UC1
        channels[i] = equalized;
    }

    // merge 把 3 个单通道重新合成 3 通道图像
    Mat dst;
    merge(channels, dst);
    return dst;
}

// ----------------------------------------------------------------------------
// 方法 C：只对 HSV 空间里的 V（亮度）分量做均衡，色调 H、饱和度 S 保持不变
//   为什么更自然：均衡拉伸的是“明暗分布”，颜色信息没有被改动，
//   所以不会出现方法 B 那种因为三通道各自拉伸不同步而造成的偏色
// ----------------------------------------------------------------------------
Mat equalizeValueChannel(const Mat& src)
{
    CV_Assert(src.type() == CV_8UC3);

    // BGR -> HSV：H 色调(0~179)、S 饱和度(0~255)、V 亮度(0~255)
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);

    vector<Mat> hsvChannels;
    split(hsv, hsvChannels);

    // 只处理下标 2（V 分量），H 和 S 原样保留
    Mat vEqualized;
    equalizeHist(hsvChannels[2], vEqualized);
    hsvChannels[2] = vEqualized;

    merge(hsvChannels, hsv);
    // HSV -> BGR 转回我们能正常观看的彩色图
    Mat dst;
    cvtColor(hsv, dst, COLOR_HSV2BGR);
    return dst;
}

// ----------------------------------------------------------------------------
// 辅助函数：把单通道图像的灰度直方图画成一张图
//   gray   : 8 位单通道图像
//   width  : 画布宽度（像素）
//   height : 画布高度（像素）
//   color  : 柱子的颜色
//   返回   : CV_8UC3 的画布
//   说明   : 为了不让某一根特别高的柱子把其它柱子压扁，纵轴按“当前直方图的
//            最大值”归一化，也就是说每张图的纵轴比例尺是它自己的；
//            并且纵轴用平方根压缩（见下面 barHeight 的计算），
//            否则某个灰度级上几万个像素的尖峰会直接把其余柱子压成 0
// ----------------------------------------------------------------------------
Mat drawHistogram(const Mat& gray, int width, int height, Scalar color)
{
    Mat canvas(height, width, CV_8UC3, Scalar(0, 0, 0));   // 黑色画布

    // calcHist 统计 0~255 每个灰度级出现的次数
    Mat hist;
    int histSize = 256;
    float range[] = { 0.0f, 256.0f };      // 灰度范围：[0, 256)
    const float* ranges[] = { range };
    calcHist(&gray, 1, 0, Mat(), hist, 1, &histSize, ranges, true, false);

    // 找出最大的计数值，作为纵轴归一化的基准
    double maxVal = 0.0;
    minMaxLoc(hist, nullptr, &maxVal);
    if (maxVal <= 0.0)
        return canvas;

    // 逐灰度级画竖直的柱子
    for (int i = 0; i < histSize; ++i)
    {
        double count = hist.at<float>(i);
        // 柱子高度：先按最大值归一化，再开平方压缩动态范围，
        // 这样“少数几个灰度级特别多”的尖峰不会把其它灰度级压成看不见
        double ratio = std::sqrt(count / maxVal);
        int barHeight = static_cast<int>(cvRound(ratio * (height - 1)));

        // 计算这个灰度级在画布上占据的 x 区间
        int x0 = static_cast<int>(static_cast<double>(i) * width / histSize);
        int x1 = static_cast<int>(static_cast<double>(i + 1) * width / histSize);
        if (x1 <= x0) x1 = x0 + 1;          // 保证至少 1 像素宽

        // 从底部往上画一个填充矩形
        rectangle(canvas,
            Point(x0, height - barHeight),
            Point(x1 - 1, height - 1),
            color, FILLED);
    }

    // 画边框和坐标提示（putText 不支持中文，这里用数字标注横轴范围）
    rectangle(canvas, Point(0, 0), Point(width - 1, height - 1), Scalar(90, 90, 90), 1);
    putText(canvas, "0", Point(3, height - 5), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(200, 200, 200), 1);
    putText(canvas, "255", Point(width - 32, height - 5), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(200, 200, 200), 1);
    return canvas;
}

// ----------------------------------------------------------------------------
// 辅助函数：打印一幅 8UC3 图像三个通道的均值、标准差、最小/最大值
//   均衡前后对比这些数字，可以看出“原来挤在一起、均衡后被拉开”
// ----------------------------------------------------------------------------
void printChannelStats(const Mat& img, const char* tag)
{
    vector<Mat> channels;
    split(img, channels);

    cout << "  " << tag << endl;
    for (int c = 0; c < 3; ++c)
    {
        Scalar mean, stddev;
        meanStdDev(channels[c], mean, stddev);        // 均值和标准差
        double minVal = 0.0, maxVal = 0.0;
        minMaxLoc(channels[c], &minVal, &maxVal);

        static const char* names[3] = { "B", "G", "R" };
        cout << "    " << names[c] << ": mean=" << setw(7) << mean[0]
            << "  std=" << setw(7) << stddev[0]
            << "  range=[" << minVal << ", " << maxVal << "]" << endl;
    }
}

int main()
{
#ifdef _WIN32
    // 控制台默认 GBK 编码，切到 UTF-8 才能正常显示源码里的中文
    SetConsoleOutputCP(CP_UTF8);
#endif
    // 把 OpenCV 日志级别设成 WARNING，关掉 INFO 级，保持控制台输出干净
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_WARNING);

    // ---------------------------------------------------------------- 读入图像
    // 这张图很暗，均衡后会从“几乎全黑”被拉到中高亮度，前后对比非常明显
    Mat src = imread("dark_text.jpg");
    if (src.empty())
    {
        cout << "无法读取 dark_text.jpg：请把图片放到程序的工作目录（在 VS Code 里 F5 运行时就是项目根目录）。" << endl;
        return -1;
    }
    // equalizeHist 只认 8 位单通道，彩色图必须是 8UC3，否则拆出来的通道类型不对
    if (src.type() != CV_8UC3)
    {
        cout << "输入图像类型不是 CV_8UC3，请换一张彩色图。" << endl;
        return -1;
    }
    cout << "图像尺寸: " << src.cols << " x " << src.rows
        << "，通道数: " << src.channels() << endl;

    // ------------------------------------------------ 方法 B：三通道各自均衡
    Mat equalizedBGR = equalizePerChannel(src);

    // ------------------------------------------------ 方法 C：只均衡 HSV 的 V
    Mat equalizedHSV = equalizeValueChannel(src);

    // ------------------------------------------------ 打印均衡前后的通道统计
    cout << fixed << setprecision(2) << "\n[均衡前]" << endl;
    printChannelStats(src, "原图");
    cout << "\n[按 BGR 分通道均衡后]" << endl;
    printChannelStats(equalizedBGR, "方法 B");
    cout << "\n[只均衡 HSV 的 V 分量后]" << endl;
    printChannelStats(equalizedHSV, "方法 C");

    // ------------------------------------------------ 画灰度直方图做前后对比
    Mat grayBefore, grayAfter;
    cvtColor(src, grayBefore, COLOR_BGR2GRAY);              // 原图转灰度
    cvtColor(equalizedHSV, grayAfter, COLOR_BGR2GRAY);      // 均衡后转灰度

    // 左右两块画布，分别放均衡前、均衡后的灰度直方图
    int panelW = 480, panelH = 300;
    Mat histBefore = drawHistogram(grayBefore, panelW, panelH, Scalar(170, 170, 170)); // 灰白色
    Mat histAfter = drawHistogram(grayAfter, panelW, panelH, Scalar(80, 220, 80)); // 绿色

    // 拼成一张对比画布：左边 before，右边 after，顶部留 30 像素写标题
    Mat compare = Mat::zeros(panelH + 30, panelW * 2 + 50, CV_8UC3);
    histBefore.copyTo(compare(Rect(0, 30, panelW, panelH)));
    histAfter.copyTo(compare(Rect(panelW + 50, 30, panelW, panelH)));
    putText(compare, "gray histogram: BEFORE equalization", Point(10, 22),
        FONT_HERSHEY_SIMPLEX, 0.5, Scalar(220, 220, 220), 1);
    putText(compare, "gray histogram: AFTER (V channel) ", Point(panelW + 60, 22),
        FONT_HERSHEY_SIMPLEX, 0.5, Scalar(220, 220, 220), 1);

    // ---------------------------------------------------------------- 显示结果
    imshow("LZ04_2 original", src);
    imshow("LZ04_2 equalize BGR channels", equalizedBGR);   // 容易偏色
    imshow("LZ04_2 equalize V of HSV", equalizedHSV);       // 颜色自然
    imshow("LZ04_2 histogram compare", compare);

    cout << "\n提示：这张图很暗，均衡后暗部噪声被一起放大，是直方图均衡的固有缺点；"
        "再对比两个结果窗口，BGR 分通道均衡后画面几乎变成灰色、还带彩色噪点，"
        "只均衡 V 分量则保住了栏杆的绿色、右侧箱子旁的蓝色。" << endl;

    waitKey(0);
    return 0;
}
