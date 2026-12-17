package dev.johnoreilly.biomedembed

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import java.io.File

class LiteRtEmbedder(
    modelFile: File,
    backend: Backend,
    override val description: String,
) : ImageTextEmbedder {
    private val engine = EmbeddingEngine(
        EmbeddingEngineConfig(
            modelPath = modelFile.absolutePath,
            backend = backend,
            visionBackend = backend,
            cacheDir = File(System.getProperty("java.io.tmpdir"), "biomedembed-litert").apply { mkdirs() }.absolutePath,
        ),
    ).apply { initialize() }

    private val options = EmbeddingOptions(normalize = true)

    override suspend fun embedImage(bytes: ByteArray): FloatArray =
        engine.computeEmbeddingAsync(listOf(InputData.Image(bytes)), options).embedding

    override suspend fun embedText(text: String): FloatArray =
        engine.computeEmbeddingAsync(listOf(InputData.Text(text)), options).embedding

    override fun close() = engine.close()
}

/**
 * Finds the model via BIOMED_MODEL_PATH, or models/<file> in the working directory or a parent
 * (so it works from the project root and from desktopApp/).
 */
fun createDesktopEmbedder(): ImageTextEmbedder {
    val fromEnv = System.getenv("BIOMED_MODEL_PATH")?.let(::File)
    val found = fromEnv?.takeIf { it.isFile }
        ?: generateSequence(File(".").absoluteFile) { it.parentFile }
            .map { File(it, "models/$MODEL_FILE_NAME") }
            .firstOrNull { it.isFile }
        ?: throw ModelNotFoundException(
            "Model not found. Download $MODEL_FILE_NAME into <project>/models/ (see README) " +
                "or set BIOMED_MODEL_PATH.",
        )
    return LiteRtEmbedder(found, Backend.CPU(), "740M · ${System.getProperty("os.arch")} CPU")
}
