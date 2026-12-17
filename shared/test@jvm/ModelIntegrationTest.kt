package dev.johnoreilly.biomedembed

import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.minutes
import kotlin.time.TimeSource

/**
 * Runs the real model end to end on the bundled cardiomegaly sample. Skipped (passes trivially)
 * when models/embeddinggemma-biomed-740m.litertlm isn't present, e.g. on CI.
 */
class ModelIntegrationTest {
    @Test
    fun zeroShotCardiomegalyWithRealModel() = runTest(timeout = 10.minutes) {
        val embedder = try {
            createDesktopEmbedder()
        } catch (e: ModelNotFoundException) {
            println("Skipping: ${e.message}")
            return@runTest
        }
        embedder.use {
            val finding = Dataset.loadManifest().findings.first { it.id == "CARDIOMEGALY" }
            val prompts = defaultPrompts.getValue(finding.id)

            val textStart = TimeSource.Monotonic.markNow()
            val positive = it.embedText(CLASSIFICATION_PROMPT_PREFIX + prompts.positive)
            val negative = it.embedText(CLASSIFICATION_PROMPT_PREFIX + prompts.negative)
            val textMs = textStart.elapsedNow().inWholeMilliseconds
            assertEquals(768, positive.size)

            val imageStart = TimeSource.Monotonic.markNow()
            val scores = finding.samples.map { s ->
                zeroShotScore(it.embedImage(Dataset.imageBytes(s.imageId)), positive, negative)
            }
            val perImageMs = imageStart.elapsedNow().inWholeMilliseconds / finding.samples.size

            val labels = finding.samples.map { s -> s.present }
            val auc = auc(scores, labels)
            println(
                "${it.description}: AUC=${auc.format(3)} rates@0=${ratesAt(0.0, scores, labels)} " +
                    "image=${perImageMs}ms text(2)=${textMs}ms",
            )
            // Loose sanity bound: well above chance on this sample.
            assertTrue(auc > 0.6, "AUC $auc")
        }
    }
}
