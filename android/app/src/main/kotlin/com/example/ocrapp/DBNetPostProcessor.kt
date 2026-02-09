package com.example.ocrapp

import android.graphics.Path
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * DBNet (Differentiable Binarization) Post-Processor for PP-OCRv5.
 *
 * Converts the probability map output from the detection model
 * into text bounding boxes using contour detection and unclipping.
 */
class DBNetPostProcessor(
    private val thresh: Float = 0.3f,
    private val boxThresh: Float = 0.6f,
    private val unclipRatio: Float = 1.5f,
    private val maxCandidates: Int = 1000,
    private val minSize: Int = 3
) {

    /**
     * Process DBNet output probability map to extract text boxes.
     *
     * @param outputData Float buffer containing the probability map
     * @param outputHeight Height of the output map
     * @param outputWidth Width of the output map
     * @param originalWidth Original image width
     * @param originalHeight Original image height
     * @param scale Scale factor used during resizing
     * @return List of detected text boxes in original image coordinates
     */
    fun process(
        outputData: FloatBuffer,
        outputHeight: Int,
        outputWidth: Int,
        originalWidth: Int,
        originalHeight: Int,
        scale: Float
    ): List<TextBox> {
        // Convert to 2D array for easier processing
        val probMap = Array(outputHeight) { FloatArray(outputWidth) }
        outputData.rewind()

        for (y in 0 until outputHeight) {
            for (x in 0 until outputWidth) {
                probMap[y][x] = outputData.get()
            }
        }

        // Create binary map using threshold
        val binaryMap = Array(outputHeight) { y ->
            BooleanArray(outputWidth) { x ->
                probMap[y][x] > thresh
            }
        }

        // Find contours using connected component analysis
        val contours = findContours(binaryMap)

        // Process each contour to get text boxes
        val boxes = mutableListOf<TextBox>()

        for (contour in contours) {
            if (contour.size < 4) continue

            // Calculate contour score (average probability)
            val score = calculateContourScore(contour, probMap)
            if (score < boxThresh) continue

            // Get minimum area rectangle
            val minRect = getMinAreaRect(contour)
            if (minRect == null || minRect.width < minSize || minRect.height < minSize) continue

            // Unclip the box to expand it
            val expandedPoints = unclipPolygon(minRect.points, unclipRatio)

            // Scale back to original image coordinates
            val scaledPoints = expandedPoints.map { point ->
                Pair(
                    point.first / scale,
                    point.second / scale
                )
            }

            // Clip to image bounds
            val clippedPoints = scaledPoints.map { point ->
                Pair(
                    point.first.coerceIn(0f, originalWidth.toFloat()),
                    point.second.coerceIn(0f, originalHeight.toFloat())
                )
            }

            boxes.add(TextBox(clippedPoints, score))

            if (boxes.size >= maxCandidates) break
        }

        // Sort boxes by position (top to bottom, left to right)
        return boxes.sortedWith(compareBy({ it.centerY() }, { it.centerX() }))
    }

    /**
     * Find contours using simple connected component labeling.
     */
    private fun findContours(binaryMap: Array<BooleanArray>): List<List<Pair<Int, Int>>> {
        val height = binaryMap.size
        val width = binaryMap[0].size
        val visited = Array(height) { BooleanArray(width) }
        val contours = mutableListOf<List<Pair<Int, Int>>>()

        for (y in 0 until height) {
            for (x in 0 until width) {
                if (binaryMap[y][x] && !visited[y][x]) {
                    val contour = mutableListOf<Pair<Int, Int>>()
                    val queue = ArrayDeque<Pair<Int, Int>>()
                    queue.add(Pair(x, y))
                    visited[y][x] = true

                    while (queue.isNotEmpty()) {
                        val (cx, cy) = queue.removeFirst()
                        contour.add(Pair(cx, cy))

                        // Check 8-connected neighbors
                        for (dy in -1..1) {
                            for (dx in -1..1) {
                                if (dx == 0 && dy == 0) continue

                                val nx = cx + dx
                                val ny = cy + dy

                                if (nx in 0 until width && ny in 0 until height &&
                                    binaryMap[ny][nx] && !visited[ny][nx]
                                ) {
                                    visited[ny][nx] = true
                                    queue.add(Pair(nx, ny))
                                }
                            }
                        }
                    }

                    if (contour.size >= minSize * minSize) {
                        contours.add(contour)
                    }
                }
            }
        }

        return contours
    }

    /**
     * Calculate the average score of a contour from the probability map.
     */
    private fun calculateContourScore(
        contour: List<Pair<Int, Int>>,
        probMap: Array<FloatArray>
    ): Float {
        if (contour.isEmpty()) return 0f

        var sum = 0f
        for ((x, y) in contour) {
            sum += probMap[y][x]
        }
        return sum / contour.size
    }

    /**
     * Get minimum area rotated rectangle for a contour.
     */
    private fun getMinAreaRect(contour: List<Pair<Int, Int>>): MinAreaRect? {
        if (contour.size < 3) return null

        // Find convex hull first
        val hull = convexHull(contour)
        if (hull.size < 3) return null

        // Use rotating calipers to find minimum area rectangle
        return rotatingCalipers(hull)
    }

    /**
     * Compute convex hull using Graham scan algorithm.
     */
    private fun convexHull(points: List<Pair<Int, Int>>): List<Pair<Float, Float>> {
        if (points.size < 3) return points.map { Pair(it.first.toFloat(), it.second.toFloat()) }

        // Find the lowest point (and leftmost if tie)
        val start = points.minWithOrNull(compareBy({ it.second }, { it.first }))!!

        // Sort by polar angle with respect to start point
        val sorted = points
            .filter { it != start }
            .sortedWith { a, b ->
                val angleA = kotlin.math.atan2(
                    (a.second - start.second).toDouble(),
                    (a.first - start.first).toDouble()
                )
                val angleB = kotlin.math.atan2(
                    (b.second - start.second).toDouble(),
                    (b.first - start.first).toDouble()
                )
                angleA.compareTo(angleB)
            }

        val hull = mutableListOf(
            Pair(start.first.toFloat(), start.second.toFloat())
        )

        for (point in sorted) {
            while (hull.size > 1 && crossProduct(
                    hull[hull.size - 2],
                    hull[hull.size - 1],
                    Pair(point.first.toFloat(), point.second.toFloat())
                ) <= 0
            ) {
                hull.removeAt(hull.size - 1)
            }
            hull.add(Pair(point.first.toFloat(), point.second.toFloat()))
        }

        return hull
    }

    private fun crossProduct(
        o: Pair<Float, Float>,
        a: Pair<Float, Float>,
        b: Pair<Float, Float>
    ): Float {
        return (a.first - o.first) * (b.second - o.second) -
                (a.second - o.second) * (b.first - o.first)
    }

    /**
     * Find minimum area rectangle using rotating calipers.
     */
    private fun rotatingCalipers(hull: List<Pair<Float, Float>>): MinAreaRect {
        val n = hull.size

        if (n < 3) {
            // Fallback: use bounding box
            val minX = hull.minOf { it.first }
            val maxX = hull.maxOf { it.first }
            val minY = hull.minOf { it.second }
            val maxY = hull.maxOf { it.second }

            return MinAreaRect(
                listOf(
                    Pair(minX, minY),
                    Pair(maxX, minY),
                    Pair(maxX, maxY),
                    Pair(minX, maxY)
                ),
                maxX - minX,
                maxY - minY
            )
        }

        var minArea = Float.MAX_VALUE
        var bestRect: List<Pair<Float, Float>>? = null
        var bestWidth = 0f
        var bestHeight = 0f

        for (i in 0 until n) {
            // Get edge vector
            val j = (i + 1) % n
            val edgeX = hull[j].first - hull[i].first
            val edgeY = hull[j].second - hull[i].second
            val edgeLen = sqrt(edgeX * edgeX + edgeY * edgeY)

            if (edgeLen < 1e-6f) continue

            // Unit vectors along and perpendicular to edge
            val ux = edgeX / edgeLen
            val uy = edgeY / edgeLen
            val vx = -uy
            val vy = ux

            // Project all points onto the edge coordinate system
            var minU = Float.MAX_VALUE
            var maxU = Float.MIN_VALUE
            var minV = Float.MAX_VALUE
            var maxV = Float.MIN_VALUE

            for (point in hull) {
                val dx = point.first - hull[i].first
                val dy = point.second - hull[i].second
                val projU = dx * ux + dy * uy
                val projV = dx * vx + dy * vy

                minU = min(minU, projU)
                maxU = max(maxU, projU)
                minV = min(minV, projV)
                maxV = max(maxV, projV)
            }

            val width = maxU - minU
            val height = maxV - minV
            val area = width * height

            if (area < minArea) {
                minArea = area
                bestWidth = width
                bestHeight = height

                // Calculate rectangle corners in original coordinates
                val baseX = hull[i].first + minU * ux + minV * vx
                val baseY = hull[i].second + minU * uy + minV * vy

                bestRect = listOf(
                    Pair(baseX, baseY),
                    Pair(baseX + width * ux, baseY + width * uy),
                    Pair(baseX + width * ux + height * vx, baseY + width * uy + height * vy),
                    Pair(baseX + height * vx, baseY + height * vy)
                )
            }
        }

        return MinAreaRect(
            bestRect ?: listOf(
                Pair(0f, 0f),
                Pair(1f, 0f),
                Pair(1f, 1f),
                Pair(0f, 1f)
            ),
            bestWidth,
            bestHeight
        )
    }

    /**
     * Expand a polygon using the unclip ratio.
     * Uses the Vatti clipping algorithm approximation.
     */
    private fun unclipPolygon(
        points: List<Pair<Float, Float>>,
        ratio: Float
    ): List<Pair<Float, Float>> {
        if (points.size < 3) return points

        // Calculate polygon area and perimeter
        var area = 0f
        var perimeter = 0f
        val n = points.size

        for (i in 0 until n) {
            val j = (i + 1) % n
            area += points[i].first * points[j].second
            area -= points[j].first * points[i].second

            val dx = points[j].first - points[i].first
            val dy = points[j].second - points[i].second
            perimeter += sqrt(dx * dx + dy * dy)
        }

        area = abs(area) / 2f

        if (perimeter < 1e-6f) return points

        // Calculate offset distance
        val distance = area * ratio / perimeter

        // Offset each edge inward/outward
        val offsetPoints = mutableListOf<Pair<Float, Float>>()

        for (i in 0 until n) {
            val prev = (i - 1 + n) % n
            val next = (i + 1) % n

            // Edge vectors
            val dx1 = points[i].first - points[prev].first
            val dy1 = points[i].second - points[prev].second
            val len1 = sqrt(dx1 * dx1 + dy1 * dy1)

            val dx2 = points[next].first - points[i].first
            val dy2 = points[next].second - points[i].second
            val len2 = sqrt(dx2 * dx2 + dy2 * dy2)

            if (len1 < 1e-6f || len2 < 1e-6f) {
                offsetPoints.add(points[i])
                continue
            }

            // Normal vectors (pointing outward)
            val nx1 = -dy1 / len1
            val ny1 = dx1 / len1
            val nx2 = -dy2 / len2
            val ny2 = dx2 / len2

            // Average normal
            val nx = (nx1 + nx2) / 2
            val ny = (ny1 + ny2) / 2
            val nLen = sqrt(nx * nx + ny * ny)

            if (nLen < 1e-6f) {
                offsetPoints.add(points[i])
                continue
            }

            // Offset point
            offsetPoints.add(
                Pair(
                    points[i].first + distance * nx / nLen,
                    points[i].second + distance * ny / nLen
                )
            )
        }

        return offsetPoints
    }

    /**
     * Minimum area rotated rectangle representation.
     */
    data class MinAreaRect(
        val points: List<Pair<Float, Float>>,
        val width: Float,
        val height: Float
    )
}
