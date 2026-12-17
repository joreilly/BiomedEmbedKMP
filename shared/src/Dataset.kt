package dev.johnoreilly.biomedembed

import dev.johnoreilly.biomedembed.resources.Res
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** A finding with a balanced sample of NIH ChestX-ray14 images (written by scripts/prepare_dataset.py). */
@Serializable
data class Finding(
    val id: String,
    val name: String,
    val present: List<String>,
    val absent: List<String>,
) {
    val samples: List<Sample> get() = present.map { Sample(it, true) } + absent.map { Sample(it, false) }
}

@Serializable
data class Manifest(val source: String, val findings: List<Finding>)

/** [present] is the dataset's reference label for the selected finding. */
data class Sample(val imageId: String, val present: Boolean)

data class PromptPair(val positive: String, val negative: String)

/** Starting prompts per finding; the user can edit them. */
val defaultPrompts: Map<String, PromptPair> = mapOf(
    "CARDIOMEGALY" to PromptPair("cardiomegaly", "heart size is normal"),
    "EFFUSION" to PromptPair("pleural effusion", "no pleural effusion"),
    "PNEUMOTHORAX" to PromptPair("pneumothorax", "no pneumothorax"),
    "ATELECTASIS" to PromptPair("atelectasis", "lungs are clear"),
    "CONSOLIDATION" to PromptPair("consolidation", "no focal consolidation"),
    "PULMONARY_EDEMA" to PromptPair("pulmonary edema", "no pulmonary edema"),
    "AIRSPACE_OPACITY" to PromptPair("airspace opacity", "lungs are clear"),
    "FRACTURE" to PromptPair("rib fracture", "no acute fracture"),
)

private val json = Json { ignoreUnknownKeys = true }

object Dataset {
    suspend fun loadManifest(): Manifest =
        json.decodeFromString(Res.readBytes("files/cxr/manifest.json").decodeToString())

    suspend fun imageBytes(imageId: String): ByteArray = Res.readBytes("files/cxr/$imageId.jpg")
}
