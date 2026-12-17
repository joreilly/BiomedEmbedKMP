package dev.johnoreilly.biomedembed

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ZeroShotTest {
    @Test
    fun cosineOfParallelAndOrthogonalVectors() {
        assertEquals(1.0, cosine(floatArrayOf(1f, 2f), floatArrayOf(2f, 4f)), 1e-9)
        assertEquals(0.0, cosine(floatArrayOf(1f, 0f), floatArrayOf(0f, 3f)), 1e-9)
    }

    @Test
    fun zeroShotScoreFavoursTheCloserPrompt() {
        val image = floatArrayOf(1f, 0.1f)
        assertTrue(zeroShotScore(image, positive = floatArrayOf(1f, 0f), negative = floatArrayOf(0f, 1f)) > 0)
        assertTrue(zeroShotScore(image, positive = floatArrayOf(0f, 1f), negative = floatArrayOf(1f, 0f)) < 0)
    }

    @Test
    fun aucIsOneForPerfectSeparationAndHalfForTies() {
        assertEquals(1.0, auc(listOf(0.9, 0.8, 0.1, 0.2), listOf(true, true, false, false)))
        assertEquals(0.0, auc(listOf(0.1, 0.2, 0.9, 0.8), listOf(true, true, false, false)))
        assertEquals(0.5, auc(listOf(0.5, 0.5), listOf(true, false)))
    }

    @Test
    fun aucMatchesMannWhitneyCount() {
        // Positives 0.8, 0.4; negatives 0.6, 0.2 -> pairs won: (0.8>0.6, 0.8>0.2, 0.4>0.2) = 3 of 4.
        assertEquals(0.75, auc(listOf(0.8, 0.4, 0.6, 0.2), listOf(true, true, false, false)))
    }

    @Test
    fun ratesAtThreshold() {
        val scores = listOf(0.8, 0.4, 0.6, 0.2)
        val labels = listOf(true, true, false, false)
        assertEquals(Rates(tpr = 0.5, fpr = 0.5), ratesAt(0.5, scores, labels))
        assertEquals(Rates(tpr = 1.0, fpr = 1.0), ratesAt(0.0, scores, labels))
    }

    @Test
    fun rocCurveRunsFromOriginToOneOne() {
        val roc = rocCurve(listOf(0.8, 0.4, 0.6, 0.2), listOf(true, true, false, false))
        assertEquals(RocPoint(0.0, 0.0), roc.first())
        assertEquals(RocPoint(1.0, 1.0), roc.last())
        assertTrue(roc.zipWithNext().all { (a, b) -> b.fpr >= a.fpr && b.tpr >= a.tpr })
    }
}
