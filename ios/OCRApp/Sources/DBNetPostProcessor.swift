import Foundation
import CoreGraphics
import Accelerate

/// DBNet (Differentiable Binarization) Post-Processor for PP-OCRv5.
///
/// Converts the probability map output from the detection model
/// into text bounding boxes using contour detection and unclipping.
public final class DBNetPostProcessor {

    private let thresh: Float
    private let boxThresh: Float
    private let unclipRatio: Float
    private let maxCandidates: Int
    private let minSize: Int

    public init(
        thresh: Float = 0.3,
        boxThresh: Float = 0.6,
        unclipRatio: Float = 1.5,
        maxCandidates: Int = 1000,
        minSize: Int = 3
    ) {
        self.thresh = thresh
        self.boxThresh = boxThresh
        self.unclipRatio = unclipRatio
        self.maxCandidates = maxCandidates
        self.minSize = minSize
    }

    /// Process DBNet output probability map to extract text boxes.
    public func process(
        outputData: Data,
        outputHeight: Int,
        outputWidth: Int,
        originalWidth: Int,
        originalHeight: Int,
        scale: Float
    ) throws -> [TextBox] {

        // Convert Data to Float array
        let floatCount = outputData.count / MemoryLayout<Float>.size
        var probArray = [Float](repeating: 0, count: floatCount)
        _ = probArray.withUnsafeMutableBytes { ptr in
            outputData.copyBytes(to: ptr)
        }

        // Convert to 2D array
        var probMap = [[Float]](repeating: [Float](repeating: 0, count: outputWidth), count: outputHeight)
        for y in 0..<outputHeight {
            for x in 0..<outputWidth {
                probMap[y][x] = probArray[y * outputWidth + x]
            }
        }

        // Create binary map
        var binaryMap = [[Bool]](repeating: [Bool](repeating: false, count: outputWidth), count: outputHeight)
        for y in 0..<outputHeight {
            for x in 0..<outputWidth {
                binaryMap[y][x] = probMap[y][x] > thresh
            }
        }

        // Find contours
        let contours = findContours(binaryMap: binaryMap)

        // Process contours to get boxes
        var boxes: [TextBox] = []

        for contour in contours {
            guard contour.count >= 4 else { continue }

            // Calculate contour score
            let score = calculateContourScore(contour: contour, probMap: probMap)
            guard score >= boxThresh else { continue }

            // Get minimum area rectangle
            guard let minRect = getMinAreaRect(contour: contour),
                  minRect.width >= Float(minSize),
                  minRect.height >= Float(minSize) else { continue }

            // Unclip the box
            let expandedPoints = unclipPolygon(points: minRect.points, ratio: unclipRatio)

            // Scale back to original coordinates
            let scaledPoints = expandedPoints.map { point in
                (point.0 / scale, point.1 / scale)
            }

            // Clip to image bounds
            let clippedPoints = scaledPoints.map { point in
                (
                    max(0, min(Float(originalWidth), point.0)),
                    max(0, min(Float(originalHeight), point.1))
                )
            }

            boxes.append(TextBox(points: clippedPoints, confidence: score))

            if boxes.count >= maxCandidates { break }
        }

        // Sort by position
        return boxes.sorted { box1, box2 in
            if abs(box1.centerY() - box2.centerY()) > 10 {
                return box1.centerY() < box2.centerY()
            }
            return box1.centerX() < box2.centerX()
        }
    }

    // MARK: - Contour Detection

    private func findContours(binaryMap: [[Bool]]) -> [[(Int, Int)]] {
        let height = binaryMap.count
        guard height > 0 else { return [] }
        let width = binaryMap[0].count

        var visited = [[Bool]](repeating: [Bool](repeating: false, count: width), count: height)
        var contours: [[(Int, Int)]] = []

        for y in 0..<height {
            for x in 0..<width {
                guard binaryMap[y][x] && !visited[y][x] else { continue }

                var contour: [(Int, Int)] = []
                var queue: [(Int, Int)] = [(x, y)]
                visited[y][x] = true

                while !queue.isEmpty {
                    let (cx, cy) = queue.removeFirst()
                    contour.append((cx, cy))

                    // 8-connected neighbors
                    for dy in -1...1 {
                        for dx in -1...1 {
                            guard dx != 0 || dy != 0 else { continue }

                            let nx = cx + dx
                            let ny = cy + dy

                            guard nx >= 0, nx < width, ny >= 0, ny < height,
                                  binaryMap[ny][nx], !visited[ny][nx] else { continue }

                            visited[ny][nx] = true
                            queue.append((nx, ny))
                        }
                    }
                }

                if contour.count >= minSize * minSize {
                    contours.append(contour)
                }
            }
        }

        return contours
    }

    private func calculateContourScore(contour: [(Int, Int)], probMap: [[Float]]) -> Float {
        guard !contour.isEmpty else { return 0 }

        var sum: Float = 0
        for (x, y) in contour {
            sum += probMap[y][x]
        }
        return sum / Float(contour.count)
    }

    // MARK: - Minimum Area Rectangle

    private struct MinAreaRect {
        let points: [(Float, Float)]
        let width: Float
        let height: Float
    }

    private func getMinAreaRect(contour: [(Int, Int)]) -> MinAreaRect? {
        guard contour.count >= 3 else { return nil }

        // Compute convex hull
        let hull = convexHull(points: contour)
        guard hull.count >= 3 else { return nil }

        return rotatingCalipers(hull: hull)
    }

    private func convexHull(points: [(Int, Int)]) -> [(Float, Float)] {
        guard points.count >= 3 else {
            return points.map { (Float($0.0), Float($0.1)) }
        }

        // Find lowest point
        guard let start = points.min(by: { a, b in
            if a.1 != b.1 { return a.1 < b.1 }
            return a.0 < b.0
        }) else { return [] }

        // Sort by polar angle
        let sorted = points.filter { $0 != start }.sorted { a, b in
            let angleA = atan2(Double(a.1 - start.1), Double(a.0 - start.0))
            let angleB = atan2(Double(b.1 - start.1), Double(b.0 - start.0))
            return angleA < angleB
        }

        var hull: [(Float, Float)] = [(Float(start.0), Float(start.1))]

        for point in sorted {
            let p = (Float(point.0), Float(point.1))
            while hull.count > 1 && crossProduct(hull[hull.count - 2], hull[hull.count - 1], p) <= 0 {
                hull.removeLast()
            }
            hull.append(p)
        }

        return hull
    }

    private func crossProduct(_ o: (Float, Float), _ a: (Float, Float), _ b: (Float, Float)) -> Float {
        return (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }

    private func rotatingCalipers(hull: [(Float, Float)]) -> MinAreaRect {
        let n = hull.count

        guard n >= 3 else {
            let minX = hull.map { $0.0 }.min() ?? 0
            let maxX = hull.map { $0.0 }.max() ?? 0
            let minY = hull.map { $0.1 }.min() ?? 0
            let maxY = hull.map { $0.1 }.max() ?? 0

            return MinAreaRect(
                points: [(minX, minY), (maxX, minY), (maxX, maxY), (minX, maxY)],
                width: maxX - minX,
                height: maxY - minY
            )
        }

        var minArea: Float = .greatestFiniteMagnitude
        var bestRect: [(Float, Float)]?
        var bestWidth: Float = 0
        var bestHeight: Float = 0

        for i in 0..<n {
            let j = (i + 1) % n
            let edgeX = hull[j].0 - hull[i].0
            let edgeY = hull[j].1 - hull[i].1
            let edgeLen = sqrt(edgeX * edgeX + edgeY * edgeY)

            guard edgeLen > 1e-6 else { continue }

            // Unit vectors
            let ux = edgeX / edgeLen
            let uy = edgeY / edgeLen
            let vx = -uy
            let vy = ux

            // Project points
            var minU: Float = .greatestFiniteMagnitude
            var maxU: Float = -.greatestFiniteMagnitude
            var minV: Float = .greatestFiniteMagnitude
            var maxV: Float = -.greatestFiniteMagnitude

            for point in hull {
                let dx = point.0 - hull[i].0
                let dy = point.1 - hull[i].1
                let projU = dx * ux + dy * uy
                let projV = dx * vx + dy * vy

                minU = min(minU, projU)
                maxU = max(maxU, projU)
                minV = min(minV, projV)
                maxV = max(maxV, projV)
            }

            let width = maxU - minU
            let height = maxV - minV
            let area = width * height

            if area < minArea {
                minArea = area
                bestWidth = width
                bestHeight = height

                let baseX = hull[i].0 + minU * ux + minV * vx
                let baseY = hull[i].1 + minU * uy + minV * vy

                bestRect = [
                    (baseX, baseY),
                    (baseX + width * ux, baseY + width * uy),
                    (baseX + width * ux + height * vx, baseY + width * uy + height * vy),
                    (baseX + height * vx, baseY + height * vy)
                ]
            }
        }

        return MinAreaRect(
            points: bestRect ?? [(0, 0), (1, 0), (1, 1), (0, 1)],
            width: bestWidth,
            height: bestHeight
        )
    }

    // MARK: - Polygon Expansion

    private func unclipPolygon(points: [(Float, Float)], ratio: Float) -> [(Float, Float)] {
        guard points.count >= 3 else { return points }

        let n = points.count

        // Calculate area and perimeter
        var area: Float = 0
        var perimeter: Float = 0

        for i in 0..<n {
            let j = (i + 1) % n
            area += points[i].0 * points[j].1
            area -= points[j].0 * points[i].1

            let dx = points[j].0 - points[i].0
            let dy = points[j].1 - points[i].1
            perimeter += sqrt(dx * dx + dy * dy)
        }

        area = abs(area) / 2

        guard perimeter > 1e-6 else { return points }

        let distance = area * ratio / perimeter

        // Offset each vertex
        var offsetPoints: [(Float, Float)] = []

        for i in 0..<n {
            let prev = (i - 1 + n) % n
            let next = (i + 1) % n

            let dx1 = points[i].0 - points[prev].0
            let dy1 = points[i].1 - points[prev].1
            let len1 = sqrt(dx1 * dx1 + dy1 * dy1)

            let dx2 = points[next].0 - points[i].0
            let dy2 = points[next].1 - points[i].1
            let len2 = sqrt(dx2 * dx2 + dy2 * dy2)

            guard len1 > 1e-6, len2 > 1e-6 else {
                offsetPoints.append(points[i])
                continue
            }

            // Outward normals
            let nx1 = -dy1 / len1
            let ny1 = dx1 / len1
            let nx2 = -dy2 / len2
            let ny2 = dx2 / len2

            // Average normal
            let nx = (nx1 + nx2) / 2
            let ny = (ny1 + ny2) / 2
            let nLen = sqrt(nx * nx + ny * ny)

            guard nLen > 1e-6 else {
                offsetPoints.append(points[i])
                continue
            }

            offsetPoints.append((
                points[i].0 + distance * nx / nLen,
                points[i].1 + distance * ny / nLen
            ))
        }

        return offsetPoints
    }
}
