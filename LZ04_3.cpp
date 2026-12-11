// ============================================================================
//  LZ04_3：用 gamma 矫正找出“曝光不足”区域里隐藏的文字
// ----------------------------------------------------------------------------
//  课堂练习 3 的要求：
//    图中有一些字，由于曝光不足无法观察到，请使用 gamma 矫正，并设置合适参数，
//    找出隐藏的信息。
//
//  这张图（dark_text.jpg，1281x720）整体非常暗：全图灰度均值只有 16 左右，
//  右侧墙面那一块的像素值集中在 0~11 之间，文字和墙面的灰度差只有 3~5 级，
//  直接看几乎是黑的。显示器只能分辨 0~255，这么小的差异被“挤”在最底部，
//  所以肉眼看不见。
//
//  为什么 gamma < 1 能把它们“拉”出来：
//    输出 = (输入/255)^gamma * 255
//    取 gamma = 0.30 时：
//        输入 4  ->  输出约 73
//        输入 8  ->  输出约 90
//    原本 4 和 8 只差 4 级，变换后差 17 级，肉眼就能分辨了。
//    （gamma > 1 的作用相反：把暗部压得更黑，会彻底看不清文字。）
//
//  本程序做了三件事：
//    1. 先用 3x3 中值滤波压掉 JPEG 压缩在暗部产生的块状噪声，
//       否则 gamma 放大暗部时会把噪声一起放大，文字更难辨认；
//    2. 用查表法做 gamma 矫正（查表法思路同 LZ04_1，256 次幂运算就够）；
//    3. 用滑动条实时调整 gamma（范围 0.05 ~ 2.00，默认 0.30），
//       同时把文字所在的墙面区域裁出来放大 3 倍显示，方便观察。
//
//  结论：gamma ≈ 0.30 时右侧墙面上的文字最清楚，隐藏的信息是：
//        「李竹老师超级帅」
// ============================================================================

#include <opencv2/opencv.hpp>   // Mat、imread、LUT、createTrackbar 等
#include <opencv2/core/utils/logger.hpp>   // cv::utils::logging::setLogLevel，用于关闭 OpenCV 日志
#include <iostream>             // 控制台输出
#include <iomanip>              // 输出小数
#include <cmath>                // std::fabs，判断 gamma 是否变化

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>            // SetConsoleOutputCP，用于让控制台正确显示中文
#endif

using namespace cv;
using namespace std;

// ----------------------------------------------------------------------------
// 图像中隐藏文字所在的区域（右侧的墙面），用 Rect(左上角x, 左上角y, 宽, 高)
// 这个矩形只用于“放大显示”，不影响 gamma 处理本身
// ----------------------------------------------------------------------------
static const Rect TEXT_ROI(845, 215, 355, 135);

// 滑动条默认位置（×100 保存）：30 表示 gamma = 0.30，正好能看清文字
static const int DEFAULT_GAMMA_X100 = 30;

// 去噪后的原图（全局变量，供滑动条回调函数使用）
static Mat g_denoised;

// ----------------------------------------------------------------------------
// 建立 gamma 查找表：Lut[i] = ((i/255)^gamma) * 255
//   和 LZ04_1 的 buildGammaLut 完全同一套思路：把 256 种输入的输出提前算好
// ----------------------------------------------------------------------------
Mat buildGammaLut(double gamma)
{
    Mat lut(1, 256, CV_8UC1);
    for (int i = 0; i < 256; ++i)
    {
        double input = i / 255.0;                       // 归一化到 [0,1]
        double output = std::pow(input, gamma);         // Output = Input^gamma
        lut.at<uchar>(0, i) = saturate_cast<uchar>(cvRound(output * 255.0));  // 放大回 0~255
    }
    return lut;
}

// ----------------------------------------------------------------------------
// 用查表法对整幅图做 gamma 矫正
//   src   : CV_8UC3 彩色图
//   gamma : 伽马值
//   返回  : 处理后的图像
// ----------------------------------------------------------------------------
Mat applyGamma(const Mat& src, double gamma)
{
    Mat lut = buildGammaLut(gamma);
    Mat dst;
    cv::LUT(src, lut, dst);     // OpenCV 的查表函数：dst(x) = lut(src(x))
    return dst;
}

// ----------------------------------------------------------------------------
// 把指定区域裁出来并放大，方便观察细节
//   src   : 输入图
//   roi   : 感兴趣区域；这里会先和图像范围求交集，防止越界
//   scale : 放大倍数
// ----------------------------------------------------------------------------
Mat cropAndZoom(const Mat& src, const Rect& roi, int scale)
{
    // roi & 图像矩形 = 两个矩形的交集，保证不会访问到图像外面
    Rect safe = roi & Rect(0, 0, src.cols, src.rows);
    if (safe.width <= 0 || safe.height <= 0)
        return src.clone();                 // 交集为空就退回整图，避免程序崩溃

    Mat crop = src(safe);                   // 取子图（浅拷贝，共享数据）
    Mat zoom;
    // INTER_NEAREST 不插值，放大后能看清原始像素块，更适合观察文字笔画
    resize(crop, zoom, Size(), scale, scale, INTER_NEAREST);
    return zoom;
}

// ----------------------------------------------------------------------------
// 滑动条回调函数：拖动滑动条时自动调用
//   pos : 当前滑动条位置（0~200），实际 gamma = pos / 100.0
// ----------------------------------------------------------------------------
void onGammaChanged(int pos, void*)
{
    double gamma = pos / 100.0;
    if (gamma <= 0.0) gamma = 0.01;         // 防止除零/非法值

    // 对去噪后的图像做 gamma 矫正
    Mat dst = applyGamma(g_denoised, gamma);

    // 窗口 1：整幅 gamma 结果
    imshow("LZ04_3 gamma", dst);

    // 窗口 2：文字区域放大 3 倍，文字是否出现一目了然
    imshow("LZ04_3 hidden text x3", cropAndZoom(dst, TEXT_ROI, 3));

    // 在控制台打印当前参数，方便记录“哪个 gamma 最合适”
    // 用 static 记一下上次打印的值：拖动时数值不变（比如重复触发）就不重复刷屏
    static double lastGamma = -1.0;
    if (std::fabs(gamma - lastGamma) > 1e-9)
    {
        lastGamma = gamma;
        cout << "gamma = " << fixed << setprecision(2) << gamma
            << (gamma < 1.0 ? "  (提亮暗部)" : "  (压暗暗部)") << endl;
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
    Mat src = imread("dark_text.jpg");
    if (src.empty())
    {
        cout << "无法读取 dark_text.jpg：请把图片放到程序的工作目录（在 VS Code 里 F5 运行时就是项目根目录）。" << endl;
        return -1;
    }
    if (src.type() != CV_8UC3)
    {
        cout << "输入图像不是 8 位 3 通道彩色图。" << endl;
        return -1;
    }
    cout << "图像尺寸: " << src.cols << " x " << src.rows << endl;

    // 统计一下有多暗：全图灰度均值只有十几，说明大部分信息都在最暗的几个灰度级里
    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    Scalar mean, stddev;
    meanStdDev(gray, mean, stddev);
    cout << "全图灰度均值 = " << fixed << setprecision(2) << mean[0]
        << "，标准差 = " << stddev[0] << "（越小说明画面越平、越暗）" << endl;

    // 统计文字区域（右墙面）的灰度范围：文字就藏在这几个灰度级里
    Rect safeRoi = TEXT_ROI & Rect(0, 0, gray.cols, gray.rows);
    double roiMin = 0.0, roiMax = 0.0;
    minMaxLoc(gray(safeRoi), &roiMin, &roiMax);
    cout << "文字区域灰度范围 = [" << roiMin << ", " << roiMax << "]"
        << "，肉眼几乎分辨不出，必须靠 gamma 拉伸暗部" << endl;

    // ------------------------------------------------ 第 1 步：中值滤波去噪
    // 3x3 中值滤波：取邻域 9 个像素的中位数，把孤立的噪点/JPEG 块噪声抹掉，
    // 同时因为是“取中位数”而不是平均，文字边缘不会被糊掉
    medianBlur(src, g_denoised, 3);

    // ------------------------------------------------ 第 2 步：创建窗口和滑动条
    // 先建窗口，再把滑动条拨到默认 gamma 并立即算一次，保证窗口一打开就能看到文字
    namedWindow("LZ04_3 gamma", WINDOW_AUTOSIZE);

    // createTrackbar(滑动条名字, 所属窗口, 当前值指针, 最大值, 回调函数)
    // 第 3 个参数传 nullptr，让 OpenCV 自己记录滑动条位置（新版 OpenCV 推荐这样做，
    // 传外部变量指针会有 deprecation 警告）；滑动条位置通过回调函数的实参拿到
    createTrackbar("gamma x100", "LZ04_3 gamma", nullptr, 200, onGammaChanged);

    // 把滑动条拨到默认位置（这里会触发一次回调，画面立即有内容）
    setTrackbarPos("gamma x100", "LZ04_3 gamma", DEFAULT_GAMMA_X100);

    // 再手动调用一次回调，确保即使平台不触发 setTrackbarPos 的回调也能画出第一帧
    onGammaChanged(DEFAULT_GAMMA_X100, nullptr);

    // 窗口 3：原始图像，方便和增强后的结果对比
    imshow("LZ04_3 original", src);

    cout << "\n请拖动滑动条调整 gamma：" << endl;
    cout << "  gamma 越小 -> 暗部拉伸越狠 -> 文字越亮，但噪声也越明显；" << endl;
    cout << "  gamma 在 0.25 ~ 0.35 之间时，右侧墙面上的文字最清楚。" << endl;
    cout << "隐藏的信息是：李竹老师超级帅" << endl;
    cout << "按任意键退出程序。" << endl;

    waitKey(0);
    return 0;
}
