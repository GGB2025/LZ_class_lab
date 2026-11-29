// 作业：Canny 边缘检测 + 最小二乘直线拟合，检测 edge.png 中物件的
//   - 上边缘、下边缘（两条长边）
//   - 右端边缘（连接上下两条长边的短竖边）
//   - 内部方孔的上、下边缘
// 每个边缘先用 Canny 找出像素点，再用最小二乘法拟合成直线 y = kx + b，
// 然后按“相邻两条拟合直线的交点”确定线段端点，使线段的头尾与实际边缘完全吻合。
// 结果用黄色细线叠加在原图上显示（窗口名 "src"）。

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// ---------- 最小二乘拟合的基础工具 ----------

// 普通最小二乘拟合 q = k*p + b（正规方程闭式解）
// k = Σ(pi - p̄)(qi - q̄) / Σ(pi - p̄)² , b = q̄ - k·p̄
void fitLeastSquares(const std::vector<cv::Point2d>& pts, double& k, double& b)
{
    const double n = static_cast<double>(pts.size());
    double meanP = 0.0;
    double meanQ = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        meanP += pts[i].x;
        meanQ += pts[i].y;
    }
    meanP /= n;
    meanQ /= n;

    double spq = 0.0;
    double spp = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        const double dp = pts[i].x - meanP;
        spq += dp * (pts[i].y - meanQ);
        spp += dp * dp;
    }
    k = (spp > 1e-9) ? spq / spp : 0.0;
    b = meanQ - k * meanP;
}

// 带异常点剔除的最小二乘：拟合 -> 去掉残差大于 tolerance 的点 -> 重新拟合，迭代若干次。
// 边缘点落在整像素行上呈阶梯状，残差本身约 ±0.5 像素，所以容差取 1.2 像素。
void fitRobust(const std::vector<cv::Point2d>& pts, double tolerance,
               double& k, double& b, std::vector<cv::Point2d>& inliers)
{
    inliers = pts;
    fitLeastSquares(inliers, k, b);

    for (int iter = 0; iter < 5; ++iter)
    {
        std::vector<cv::Point2d> kept;
        for (size_t i = 0; i < inliers.size(); ++i)
        {
            if (std::fabs(inliers[i].y - (k * inliers[i].x + b)) <= tolerance)
                kept.push_back(inliers[i]);
        }
        if (kept.size() == inliers.size() || kept.size() < 3)
            break;
        inliers.swap(kept);
        fitLeastSquares(inliers, k, b);
    }
}

// 用主成分分析（PCA）估计点集的主方向斜率 dq/dp。
// 一组互相平行的长边缘，其点集协方差矩阵的最大特征向量就是边缘方向。
double pcaSlope(const std::vector<cv::Point2d>& pts)
{
    double meanP = 0.0;
    double meanQ = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        meanP += pts[i].x;
        meanQ += pts[i].y;
    }
    meanP /= static_cast<double>(pts.size());
    meanQ /= static_cast<double>(pts.size());

    double spp = 0.0, sqq = 0.0, spq = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        const double dp = pts[i].x - meanP;
        const double dq = pts[i].y - meanQ;
        spp += dp * dp;
        sqq += dq * dq;
        spq += dp * dq;
    }
    spp /= static_cast<double>(pts.size());
    sqq /= static_cast<double>(pts.size());
    spq /= static_cast<double>(pts.size());

    const double trace = spp + sqq;
    const double det = spp * sqq - spq * spq;
    const double lambdaMax = trace / 2.0 + std::sqrt(std::max(trace * trace / 4.0 - det, 0.0));

    // 最大特征值对应的特征向量
    double dp = spq;
    double dq = lambdaMax - spp;
    if (std::fabs(dp) < 1e-12)
    {
        dp = lambdaMax - sqq;
        dq = spq;
    }
    if (std::fabs(dp) < 1e-12)
        return 0.0;
    return dq / dp;
}

// 把按 key 排序后的点下标切分成若干“连续段”：相邻 key 差值大于 gap 就断开
std::vector<std::vector<size_t>> splitRuns(const std::vector<double>& key, double gap)
{
    std::vector<size_t> order(key.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(),
              [&key](size_t a, size_t b) { return key[a] < key[b]; });

    std::vector<std::vector<size_t>> runs;
    if (order.empty())
        return runs;

    std::vector<size_t> cur(1, order[0]);
    for (size_t i = 1; i < order.size(); ++i)
    {
        if (key[order[i]] - key[order[i - 1]] > gap)
        {
            runs.push_back(cur);
            cur.clear();
        }
        cur.push_back(order[i]);
    }
    runs.push_back(cur);
    return runs;
}

// ---------- 核心：把一组平行边缘的像素点分成若干条独立的直线 ----------

// 输入 pts 已是 (p, q) 形式，直线模型 q = k*p + b。
// 思路：
//   1. 用当前斜率 k 计算每条直线的截距 b = q - k*p，截距相近的点属于同一条直线 -> 一维聚类；
//   2. 同一簇里在 p 方向断开的地方（如物件上边缘与方孔上边缘之间）拆成独立线段；
//   3. 只保留足够长、点数足够多的线段；
//   4. 这些保留的线段再共用同一个斜率做“平行约束最小二乘”更新 k，回到第 1 步，迭代收敛。
std::vector<std::vector<cv::Point2d>> groupParallelEdges(
    const std::vector<cv::Point2d>& pts, double initialSlope,
    double minSpan, size_t minPoints, double& slopeOut)
{
    std::vector<std::vector<cv::Point2d>> groups;
    if (pts.size() < minPoints)
    {
        slopeOut = initialSlope;
        return groups;
    }

    double slope = initialSlope;

    for (int iter = 0; iter < 6; ++iter)
    {
        // 1. 按截距聚类
        std::vector<double> intercepts(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            intercepts[i] = pts[i].y - slope * pts[i].x;

        std::vector<std::vector<size_t>> clusters = splitRuns(intercepts, 1.2);

        // 2. 每簇内部再按 p 方向断开，并筛选长度
        groups.clear();
        for (size_t c = 0; c < clusters.size(); ++c)
        {
            std::vector<double> pValues(clusters[c].size());
            for (size_t i = 0; i < clusters[c].size(); ++i)
                pValues[i] = pts[clusters[c][i]].x;

            std::vector<std::vector<size_t>> localRuns = splitRuns(pValues, 3.0);
            for (size_t r = 0; r < localRuns.size(); ++r)
            {
                const std::vector<size_t>& local = localRuns[r];
                if (local.size() < minPoints)
                    continue;

                double pMin = pts[clusters[c][local[0]]].x;
                double pMax = pMin;
                std::vector<cv::Point2d> group;
                for (size_t i = 0; i < local.size(); ++i)
                {
                    const cv::Point2d& pt = pts[clusters[c][local[i]]];
                    group.push_back(pt);
                    pMin = std::min(pMin, pt.x);
                    pMax = std::max(pMax, pt.x);
                }
                if (pMax - pMin < minSpan)
                    continue;
                groups.push_back(group);
            }
        }

        if (groups.size() < 2)
            break;

        // 3. 平行约束最小二乘更新公共斜率：
        //    E = Σ_groups Σ (q - k*p - b_g)² ，对每个 b_g 求偏导为 0 得 b_g = q̄_g - k·p̄_g，
        //    代回后对 k 求导得 k = Σ Σ(p-p̄_g)(q-q̄_g) / Σ Σ(p-p̄_g)²
        double num = 0.0;
        double den = 0.0;
        for (size_t g = 0; g < groups.size(); ++g)
        {
            double meanP = 0.0;
            double meanQ = 0.0;
            for (size_t i = 0; i < groups[g].size(); ++i)
            {
                meanP += groups[g][i].x;
                meanQ += groups[g][i].y;
            }
            meanP /= static_cast<double>(groups[g].size());
            meanQ /= static_cast<double>(groups[g].size());

            for (size_t i = 0; i < groups[g].size(); ++i)
            {
                const double dp = groups[g][i].x - meanP;
                num += dp * (groups[g][i].y - meanQ);
                den += dp * dp;
            }
        }
        const double newSlope = (den > 1e-9) ? num / den : slope;
        if (std::fabs(newSlope - slope) < 1e-4)
        {
            slope = newSlope;
            break;
        }
        slope = newSlope;
    }

    slopeOut = slope;
    return groups;
}

// 求“水平方向直线 y = k*x + b”与“垂直方向直线 x = m*y + c”的交点（px, py）
// 把 x = m*y + c 代入 y = k*x + b：
//   y = k*(m*y + c) + b  ->  y*(1 - k*m) = k*c + b  ->  y = (k*c + b) / (1 - k*m)
bool intersectHorizontalVertical(double k, double b, double m, double c, cv::Point2d& cross)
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

        // 1. 灰度化 + 高斯平滑 + Canny 边缘检测
        cv::Mat gray;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        cv::Mat blurred;
        cv::GaussianBlur(gray, blurred, cv::Size(3, 3), 0);

        cv::Mat edges;
        const double cannyLow = 40.0;
        const double cannyHigh = 120.0;
        cv::Canny(blurred, edges, cannyLow, cannyHigh);

        // 2. 用 Sobel 梯度方向把边缘像素分成“近水平”和“近垂直”两类：
        //    梯度方向旋转 90° 就是边缘自身的走向。近水平的是一条条长边，近垂直的是两端短边。
        cv::Mat gradX;
        cv::Mat gradY;
        cv::Sobel(blurred, gradX, CV_32F, 1, 0, 3);
        cv::Sobel(blurred, gradY, CV_32F, 0, 1, 3);

        std::vector<cv::Point2d> horizontalPoints;   // (x, y)
        std::vector<cv::Point2d> verticalPoints;     // (x, y)
        for (int y = 0; y < edges.rows; ++y)
        {
            for (int x = 0; x < edges.cols; ++x)
            {
                if (edges.at<uchar>(y, x) == 0)
                    continue;
                double angle = std::atan2(gradY.at<float>(y, x), gradX.at<float>(y, x)) * 180.0 / CV_PI;
                angle = std::fmod(angle + 90.0, 180.0);
                if (angle < 0.0)
                    angle += 180.0;

                if (angle < 25.0 || angle > 155.0)
                    horizontalPoints.push_back(cv::Point2d(x, y));
                else if (angle > 65.0 && angle < 115.0)
                    verticalPoints.push_back(cv::Point2d(x, y));
            }
        }

        std::cout << "图片: " << imagePath << " (" << src.cols << " x " << src.rows << ")" << std::endl;
        std::cout << "Canny(" << cannyLow << ", " << cannyHigh << ") 边缘像素: "
                  << cv::countNonZero(edges)
                  << "，其中近水平 " << horizontalPoints.size()
                  << " 个，近垂直 " << verticalPoints.size() << " 个" << std::endl;

        // 3. 拟合物件上边缘、下边缘、方孔上边缘、方孔下边缘（4 条互相平行的近水平边）
        double horizontalSlope = 0.0;
        std::vector<std::vector<cv::Point2d>> horizontalGroups = groupParallelEdges(
            horizontalPoints, pcaSlope(horizontalPoints), 15.0, 6, horizontalSlope);

        struct Edge
        {
            double k;
            double b;
            double pMin;
            double pMax;
            std::string name;
        };
        std::vector<Edge> horizontalEdges;
        for (size_t g = 0; g < horizontalGroups.size(); ++g)
        {
            double k = 0.0;
            double b = 0.0;
            std::vector<cv::Point2d> inliers;
            fitRobust(horizontalGroups[g], 1.2, k, b, inliers);

            Edge edge;
            edge.k = k;
            edge.b = b;
            edge.pMin = inliers.front().x;
            edge.pMax = inliers.front().x;
            for (size_t i = 0; i < inliers.size(); ++i)
            {
                edge.pMin = std::min(edge.pMin, inliers[i].x);
                edge.pMax = std::max(edge.pMax, inliers[i].x);
            }
            horizontalEdges.push_back(edge);
        }
        // 按截距从上到下排序：第 0 条是上边缘，最后一条是下边缘，中间两条是方孔上下边缘
        std::sort(horizontalEdges.begin(), horizontalEdges.end(),
                  [](const Edge& a, const Edge& b) { return a.b < b.b; });

        if (horizontalEdges.size() < 2)
        {
            std::cerr << "近水平边缘不足，无法拟合。" << std::endl;
            return 1;
        }
        horizontalEdges.front().name = "upper edge";
        horizontalEdges.back().name = "lower edge";
        for (size_t i = 1; i + 1 < horizontalEdges.size(); ++i)
            horizontalEdges[i].name = (i == 1) ? "slot upper edge" : "slot lower edge";

        // 4. 拟合右端近垂直边缘：
        //    把点换成 (p, q) = (y, x)，直线模型变成 x = m*y + c；
        //    近垂直线在 x 方向分成若干簇（左端圆弧、方孔两边、小孔、右端），取最右边的一簇。
        std::vector<cv::Point2d> verticalSwapped;
        verticalSwapped.reserve(verticalPoints.size());
        for (size_t i = 0; i < verticalPoints.size(); ++i)
            verticalSwapped.push_back(cv::Point2d(verticalPoints[i].y, verticalPoints[i].x));

        double verticalSlope = 0.0;
        std::vector<std::vector<cv::Point2d>> verticalGroups = groupParallelEdges(
            verticalSwapped, 0.0, 10.0, 8, verticalSlope);

        if (verticalGroups.empty())
        {
            std::cerr << "近垂直边缘不足，无法拟合右端边缘。" << std::endl;
            return 1;
        }

        size_t rightGroup = 0;
        double rightGroupMean = -1e18;
        for (size_t g = 0; g < verticalGroups.size(); ++g)
        {
            double meanX = 0.0;
            for (size_t i = 0; i < verticalGroups[g].size(); ++i)
                meanX += verticalGroups[g][i].y;   // (p, q) 里 q 就是 x
            meanX /= static_cast<double>(verticalGroups[g].size());
            if (meanX > rightGroupMean)
            {
                rightGroupMean = meanX;
                rightGroup = g;
            }
        }

        double rightM = 0.0;   // x = rightM * y + rightC
        double rightC = 0.0;
        std::vector<cv::Point2d> rightInliers;
        fitRobust(verticalGroups[rightGroup], 1.2, rightM, rightC, rightInliers);

        // 5. 由相邻两条拟合直线的交点得到角点，使线段头尾与实际边缘吻合
        //    上/下边缘与右端边缘的交点 = 右上、右下两个角点
        cv::Point2d topRight;
        cv::Point2d bottomRight;
        intersectHorizontalVertical(horizontalEdges.front().k, horizontalEdges.front().b,
                                    rightM, rightC, topRight);
        intersectHorizontalVertical(horizontalEdges.back().k, horizontalEdges.back().b,
                                    rightM, rightC, bottomRight);

        std::cout << "拟合结果（最小二乘）:" << std::endl;
        for (size_t i = 0; i < horizontalEdges.size(); ++i)
        {
            std::cout << "  " << horizontalEdges[i].name
                      << ": y = " << horizontalEdges[i].k << "x + (" << horizontalEdges[i].b << ")"
                      << " , 边缘点 x 范围 [" << horizontalEdges[i].pMin << ", "
                      << horizontalEdges[i].pMax << "]" << std::endl;
        }
        std::cout << "  right end edge: x = " << rightM << "y + (" << rightC << ")" << std::endl;
        std::cout << "  右上角点 = (" << topRight.x << ", " << topRight.y << ")"
                  << "，右下角点 = (" << bottomRight.x << ", " << bottomRight.y << ")" << std::endl;

        // 6. 生成最终的 5 条线段：长边从自身最左侧边缘点画到角点，右端边连接两个角点，
        //    方孔的上下边从自身最左侧画到自身最右侧，端点都与实际边缘点吻合
        std::vector<std::pair<cv::Point2d, cv::Point2d>> segments;

        const Edge& topEdge = horizontalEdges.front();
        const Edge& bottomEdge = horizontalEdges.back();
        segments.push_back(std::make_pair(
            cv::Point2d(topEdge.pMin, topEdge.k * topEdge.pMin + topEdge.b), topRight));
        segments.push_back(std::make_pair(
            cv::Point2d(bottomEdge.pMin, bottomEdge.k * bottomEdge.pMin + bottomEdge.b), bottomRight));
        segments.push_back(std::make_pair(topRight, bottomRight));

        for (size_t i = 1; i + 1 < horizontalEdges.size(); ++i)
        {
            const Edge& e = horizontalEdges[i];
            segments.push_back(std::make_pair(
                cv::Point2d(e.pMin, e.k * e.pMin + e.b),
                cv::Point2d(e.pMax, e.k * e.pMax + e.b)));
        }

        // 7. 结果显示：等比放大后画 1 像素黄色的抗锯齿轮廓线，等比放大不会改变形状比例
        const int scale = 5;
        cv::Mat view;
        cv::resize(src, view, cv::Size(), scale, scale, cv::INTER_LINEAR);

        const cv::Scalar yellow(0, 255, 255);
        for (size_t i = 0; i < segments.size(); ++i)
        {
            const cv::Point p1(cvRound(segments[i].first.x * scale), cvRound(segments[i].first.y * scale));
            const cv::Point p2(cvRound(segments[i].second.x * scale), cvRound(segments[i].second.y * scale));
            cv::line(view, p1, p2, yellow, 1, cv::LINE_AA);
        }

        std::cout << "共绘制 " << segments.size() << " 条拟合直线，显示尺寸 "
                  << view.cols << " x " << view.rows << "（原图 x" << scale << " 等比放大）" << std::endl;

        cv::namedWindow("src", cv::WINDOW_AUTOSIZE);
        cv::imshow("src", view);
        std::cout << "在图像窗口中按键盘键退出。" << std::endl;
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