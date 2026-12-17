package dev.johnoreilly.biomedembed

/**
 * Maps chest X-ray images and text into EmbeddingGemma for Biomedicine's shared embedding space.
 * Implemented per platform on top of LiteRT-LM's `EmbeddingEngine`.
 */
interface ImageTextEmbedder : AutoCloseable {
    /** Human-readable model + backend, e.g. "740M · Tensor G5 NPU". */
    val description: String

    /** Embeds an encoded (JPEG/PNG) image. */
    suspend fun embedImage(bytes: ByteArray): FloatArray

    /** Embeds text as-is; callers add any task prefix. */
    suspend fun embedText(text: String): FloatArray
}

/** Thrown when the model file hasn't been downloaded/pushed yet; [message] says where it should go. */
class ModelNotFoundException(message: String) : Exception(message)

const val MODEL_FILE_NAME = "embeddinggemma-biomed-740m.litertlm"

/**
 * Task prefix for the text side of zero-shot classification, as used by Google's CXR demo
 * (embedder.py). Images take no prefix.
 */
const val CLASSIFICATION_PROMPT_PREFIX = "task: classification | query: "
