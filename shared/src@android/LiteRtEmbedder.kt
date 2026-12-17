package dev.johnoreilly.biomedembed

import android.content.Context
import android.os.Build
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import java.io.File

class LiteRtEmbedder(
    modelFile: File,
    backend: Backend,
    cacheDir: File,
    override val description: String,
    visionTokensPerImage: Int? = null,
) : ImageTextEmbedder {
    private val engine = EmbeddingEngine(
        EmbeddingEngineConfig(
            modelPath = modelFile.absolutePath,
            backend = backend,
            visionBackend = backend,
            cacheDir = cacheDir.absolutePath,
            // On the NPU bundle, loads only this vision signature rather than all of them
            // (see the litert-community model card).
            visionTokensPerImage = visionTokensPerImage,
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
 * LiteRT looks for the Tensor dispatch library on disk under the directory passed to
 * Backend.NPU. Modern APKs keep native libs uncompressed inside the APK (nothing in
 * nativeLibraryDir), and the Toolchain doesn't expose AGP's useLegacyPackaging, so copy the NPU
 * libraries out of our own APK once per install.
 */
private fun npuLibraryDir(context: Context): File {
    val nativeDir = File(context.applicationInfo.nativeLibraryDir)
    if (File(nativeDir, NPU_DISPATCH_LIB).isFile) return nativeDir

    val dir = File(context.codeCacheDir, "litert-npu").apply { mkdirs() }
    val stamp = File(dir, ".apk-${File(context.applicationInfo.sourceDir).lastModified()}")
    if (!stamp.exists()) {
        dir.listFiles()?.forEach { it.delete() }
        java.util.zip.ZipFile(context.applicationInfo.sourceDir).use { apk ->
            for (name in NPU_LIBS) {
                val entry = apk.getEntry("lib/arm64-v8a/$name") ?: continue
                apk.getInputStream(entry).use { input -> File(dir, name).outputStream().use { input.copyTo(it) } }
            }
        }
        stamp.createNewFile()
    }
    return dir
}

private const val NPU_DISPATCH_LIB = "libLiteRtDispatch_GoogleTensor.so"
private val NPU_LIBS = listOf(NPU_DISPATCH_LIB, "libLiteRtCompilerPlugin_google_tensor.so")

/** Medical default from the model card; 70 and 140 are the faster, lower-detail options. */
private const val MEDICAL_VISION_TOKENS = 280

/**
 * Model files are adb-pushed to the app's external files dir (see README). Prefers the
 * precompiled Tensor NPU bundle matching this phone's chip, and falls back to the CPU one.
 */
fun createAndroidEmbedder(context: Context): ImageTextEmbedder {
    val filesDir = context.getExternalFilesDir(null)
        ?: throw ModelNotFoundException("External files dir unavailable")
    val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else ""
    val npuFile = when (soc) {
        "Tensor G5" -> "embeddinggemma-biomed-740m_Google_Tensor_G5.litertlm"
        "Tensor G6" -> "embeddinggemma-biomed-740m_Google_Tensor_G6.litertlm"
        else -> null
    }?.let { File(filesDir, it) }

    if (npuFile?.isFile == true) {
        return LiteRtEmbedder(
            modelFile = npuFile,
            backend = Backend.NPU(nativeLibraryDir = npuLibraryDir(context).absolutePath),
            cacheDir = context.cacheDir,
            description = "740M · $soc NPU",
            visionTokensPerImage = MEDICAL_VISION_TOKENS,
        )
    }
    val cpuFile = File(filesDir, MODEL_FILE_NAME)
    if (cpuFile.isFile) {
        return LiteRtEmbedder(cpuFile, Backend.CPU(), context.cacheDir, "740M · CPU")
    }
    throw ModelNotFoundException(
        "Model not found. Push $MODEL_FILE_NAME${npuFile?.let { " (or ${it.name})" } ?: ""} to " +
            "${filesDir.absolutePath} with adb (see README).",
    )
}
