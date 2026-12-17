package dev.johnoreilly.biomedembed

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.time.TimeSource

sealed interface ModelStatus {
    data object Loading : ModelStatus
    data class Ready(val description: String, val loadMs: Long) : ModelStatus
    data class Failed(val message: String) : ModelStatus
}

data class Evaluation(
    /** Zero-shot score per image id. */
    val scores: Map<String, Double>,
    val auc: Double,
    val roc: List<RocPoint>,
    val promptMs: Long,
) {
    val minScore: Double get() = scores.values.min()
    val maxScore: Double get() = scores.values.max()
}

data class UiState(
    val findings: List<Finding> = emptyList(),
    val selected: Finding? = null,
    val positivePrompt: String = "",
    val negativePrompt: String = "",
    val modelStatus: ModelStatus = ModelStatus.Loading,
    val embeddedCount: Int = 0,
    val isEmbedding: Boolean = false,
    val averageImageMs: Long? = null,
    val isEvaluating: Boolean = false,
    val evaluation: Evaluation? = null,
    val threshold: Double = 0.0,
    val error: String? = null,
) {
    val samples: List<Sample> get() = selected?.samples.orEmpty()
    val allEmbedded: Boolean get() = samples.isNotEmpty() && embeddedCount == samples.size
    val isBusy: Boolean get() = isEmbedding || isEvaluating

    fun rates(): Rates? = evaluation?.let { e ->
        ratesAt(threshold, samples.map { e.scores.getValue(it.imageId) }, samples.map { it.present })
    }
}

class ZeroShotViewModel(private val createEmbedder: () -> ImageTextEmbedder) : ViewModel() {
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var embedder: ImageTextEmbedder? = null

    /** Images overlap between findings, so embeddings are cached by image id for the session. */
    private val imageEmbeddings = mutableMapOf<String, FloatArray>()
    private val imageTimingsMs = mutableListOf<Long>()
    private var work: Job? = null

    init {
        viewModelScope.launch {
            val findings = Dataset.loadManifest().findings
            _state.update { it.copy(findings = findings) }
            findings.firstOrNull()?.let(::selectFinding)

            val start = TimeSource.Monotonic.markNow()
            val result = withContext(Dispatchers.Default) { runCatching { createEmbedder() } }
            result
                .onSuccess {
                    embedder = it
                    val ms = start.elapsedNow().inWholeMilliseconds
                    _state.update { s -> s.copy(modelStatus = ModelStatus.Ready(it.description, ms)) }
                }
                .onFailure { e ->
                    _state.update { it.copy(modelStatus = ModelStatus.Failed(e.message ?: e.toString())) }
                }
        }
    }

    fun selectFinding(finding: Finding) {
        work?.cancel()
        val prompts = defaultPrompts[finding.id] ?: PromptPair(finding.name.lowercase(), "normal chest x-ray")
        _state.update {
            it.copy(
                selected = finding,
                positivePrompt = prompts.positive,
                negativePrompt = prompts.negative,
                embeddedCount = finding.samples.count { s -> s.imageId in imageEmbeddings },
                isEmbedding = false,
                isEvaluating = false,
                evaluation = null,
                threshold = 0.0,
                error = null,
            )
        }
    }

    fun setPositivePrompt(text: String) = _state.update { it.copy(positivePrompt = text) }

    fun setNegativePrompt(text: String) = _state.update { it.copy(negativePrompt = text) }

    fun setThreshold(value: Double) = _state.update { it.copy(threshold = value) }

    /** Embeds any not-yet-embedded images for the selected finding, then evaluates. */
    fun embedImages() {
        val engine = embedder ?: return
        val samples = _state.value.samples
        work?.cancel()
        work = viewModelScope.launch {
            _state.update { it.copy(isEmbedding = true, error = null) }
            try {
                for (sample in samples) {
                    if (sample.imageId in imageEmbeddings) continue
                    val bytes = Dataset.imageBytes(sample.imageId)
                    val start = TimeSource.Monotonic.markNow()
                    val vector = withContext(Dispatchers.Default) { engine.embedImage(bytes) }
                    imageTimingsMs += start.elapsedNow().inWholeMilliseconds
                    imageEmbeddings[sample.imageId] = vector
                    _state.update {
                        it.copy(
                            embeddedCount = samples.count { s -> s.imageId in imageEmbeddings },
                            averageImageMs = imageTimingsMs.average().toLong(),
                        )
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(error = "Embedding failed: ${e.message}") }
                return@launch
            } finally {
                _state.update { it.copy(isEmbedding = false) }
            }
            evaluateNow()
        }
    }

    fun evaluate() {
        work?.cancel()
        work = viewModelScope.launch { evaluateNow() }
    }

    private suspend fun evaluateNow() {
        val engine = embedder ?: return
        val s = _state.value
        if (!s.allEmbedded) return
        _state.update { it.copy(isEvaluating = true, error = null) }
        try {
            val start = TimeSource.Monotonic.markNow()
            val (positive, negative) = withContext(Dispatchers.Default) {
                engine.embedText(CLASSIFICATION_PROMPT_PREFIX + s.positivePrompt.trim()) to
                    engine.embedText(CLASSIFICATION_PROMPT_PREFIX + s.negativePrompt.trim())
            }
            val promptMs = start.elapsedNow().inWholeMilliseconds
            val scores = s.samples.associate {
                it.imageId to zeroShotScore(imageEmbeddings.getValue(it.imageId), positive, negative)
            }
            val ordered = s.samples.map { scores.getValue(it.imageId) }
            val labels = s.samples.map { it.present }
            _state.update {
                it.copy(
                    evaluation = Evaluation(scores, auc(ordered, labels), rocCurve(ordered, labels), promptMs),
                    // 0 = "closer to the positive prompt than the negative one".
                    threshold = 0.0,
                )
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            _state.update { it.copy(error = "Evaluation failed: ${e.message}") }
        } finally {
            _state.update { it.copy(isEvaluating = false) }
        }
    }

    override fun onCleared() {
        embedder?.close()
    }
}
