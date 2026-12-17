package dev.johnoreilly.biomedembed

import kotlin.math.sqrt

/** Cosine similarity; doesn't assume the inputs are normalised. */
fun cosine(a: FloatArray, b: FloatArray): Double {
    require(a.size == b.size) { "Dimension mismatch: ${a.size} vs ${b.size}" }
    var dot = 0.0
    var na = 0.0
    var nb = 0.0
    for (i in a.indices) {
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    }
    return if (na == 0.0 || nb == 0.0) 0.0 else dot / (sqrt(na) * sqrt(nb))
}

/** Zero-shot score: positive when the image is closer to the positive prompt than the negative one. */
fun zeroShotScore(image: FloatArray, positive: FloatArray, negative: FloatArray): Double =
    cosine(image, positive) - cosine(image, negative)

data class RocPoint(val fpr: Double, val tpr: Double)

data class Rates(val tpr: Double, val fpr: Double)

/**
 * Area under the ROC curve: the probability that a random positive scores higher than a random
 * negative (ties count half). NaN if either class is empty.
 */
fun auc(scores: List<Double>, labels: List<Boolean>): Double {
    require(scores.size == labels.size)
    val pos = scores.filterIndexed { i, _ -> labels[i] }
    val neg = scores.filterIndexed { i, _ -> !labels[i] }
    if (pos.isEmpty() || neg.isEmpty()) return Double.NaN
    var wins = 0.0
    for (p in pos) for (n in neg) {
        wins += when {
            p > n -> 1.0
            p == n -> 0.5
            else -> 0.0
        }
    }
    return wins / (pos.size * neg.size)
}

/** Predicts "present" when score >= threshold. */
fun ratesAt(threshold: Double, scores: List<Double>, labels: List<Boolean>): Rates {
    val p = labels.count { it }
    val n = labels.size - p
    val tp = scores.indices.count { labels[it] && scores[it] >= threshold }
    val fp = scores.indices.count { !labels[it] && scores[it] >= threshold }
    return Rates(
        tpr = if (p == 0) 0.0 else tp.toDouble() / p,
        fpr = if (n == 0) 0.0 else fp.toDouble() / n,
    )
}

/** ROC curve from (0,0) to (1,1), one point per distinct score used as a threshold. */
fun rocCurve(scores: List<Double>, labels: List<Boolean>): List<RocPoint> {
    val thresholds = scores.distinct().sortedDescending()
    return buildList {
        add(RocPoint(0.0, 0.0))
        thresholds.forEach { t -> ratesAt(t, scores, labels).let { add(RocPoint(it.fpr, it.tpr)) } }
        add(RocPoint(1.0, 1.0))
    }
}
