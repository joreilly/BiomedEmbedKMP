package dev.johnoreilly.biomedembed

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import org.jetbrains.compose.resources.decodeToImageBitmap
import kotlin.math.roundToInt

private val Disagree = Color(0xFFD93025)
private val PresentBadge = Color(0xFFFBE3A6)

@Composable
fun App(createEmbedder: () -> ImageTextEmbedder) {
    val viewModel = viewModel { ZeroShotViewModel(createEmbedder) }
    val state by viewModel.state.collectAsStateWithLifecycle()
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) {
        Surface(Modifier.fillMaxSize()) {
            ZeroShotScreen(state, viewModel, Modifier.safeDrawingPadding())
        }
    }
}

@Composable
private fun ZeroShotScreen(state: UiState, vm: ZeroShotViewModel, modifier: Modifier = Modifier) {
    LazyVerticalGrid(
        columns = GridCells.Adaptive(150.dp),
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        item(span = { GridItemSpan(maxLineSpan) }) { Header(state) }
        item(span = { GridItemSpan(maxLineSpan) }) { Controls(state, vm) }
        state.evaluation?.let { eval ->
            item(span = { GridItemSpan(maxLineSpan) }) { Results(state, eval, vm) }
        }
        items(state.samples, key = { it.imageId }) { sample ->
            XrayTile(sample, state.evaluation?.scores?.get(sample.imageId), state.threshold)
        }
    }
}

@Composable
private fun Header(state: UiState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Zero-shot chest X-ray classification", style = MaterialTheme.typography.headlineSmall)
        Text(
            "EmbeddingGemma for Biomedicine, on-device with LiteRT-LM. Each X-ray is scored by whether " +
                "its embedding is closer to the positive or the negative text prompt. No training.",
            style = MaterialTheme.typography.bodyMedium,
        )
        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
            Text(
                "Developer demo, not for clinical use. Images are from the public, anonymised NIH " +
                    "ChestX-ray14 dataset; labels were extracted automatically from reports and can be wrong.",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(12.dp),
            )
        }
        when (val m = state.modelStatus) {
            ModelStatus.Loading -> Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                Text("  Loading model…", style = MaterialTheme.typography.bodyMedium)
            }
            is ModelStatus.Ready -> Text(
                "Model: ${m.description} (loaded in ${m.loadMs} ms)",
                style = MaterialTheme.typography.labelLarge,
            )
            is ModelStatus.Failed -> Text(m.message, color = MaterialTheme.colorScheme.error)
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Controls(state: UiState, vm: ZeroShotViewModel) {
    val ready = state.modelStatus is ModelStatus.Ready
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("1. Finding", style = MaterialTheme.typography.titleMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            state.findings.forEach { f ->
                FilterChip(
                    selected = f == state.selected,
                    onClick = { vm.selectFinding(f) },
                    label = { Text(f.name) },
                    enabled = !state.isEmbedding,
                )
            }
        }
        Text(
            "${state.samples.count { it.present }} with the finding, ${state.samples.count { !it.present }} without, " +
                "per the dataset's labels.",
            style = MaterialTheme.typography.bodySmall,
        )

        Text("2. Prompts", style = MaterialTheme.typography.titleMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            OutlinedTextField(
                value = state.positivePrompt,
                onValueChange = vm::setPositivePrompt,
                label = { Text("Positive (present)") },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
            OutlinedTextField(
                value = state.negativePrompt,
                onValueChange = vm::setNegativePrompt,
                label = { Text("Negative (absent)") },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button(onClick = vm::embedImages, enabled = ready && !state.isBusy && !state.allEmbedded) {
                Text(if (state.allEmbedded) "Images embedded" else "Embed ${state.samples.size} images")
            }
            OutlinedButton(onClick = vm::evaluate, enabled = ready && !state.isBusy && state.allEmbedded) {
                Text("Evaluate")
            }
            if (state.isEvaluating) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
        }
        if (state.isEmbedding || state.embeddedCount in 1 until state.samples.size) {
            LinearProgressIndicator(
                progress = { state.embeddedCount / state.samples.size.toFloat() },
                modifier = Modifier.fillMaxWidth(),
            )
        }
        if (state.embeddedCount > 0) {
            Text(
                "${state.embeddedCount}/${state.samples.size} embedded" +
                    (state.averageImageMs?.let { " · avg $it ms per image" } ?: ""),
                style = MaterialTheme.typography.bodySmall,
            )
        }
        state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    }
}

@Composable
private fun Results(state: UiState, eval: Evaluation, vm: ZeroShotViewModel) {
    val rates = state.rates() ?: return
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("3. Results", style = MaterialTheme.typography.titleMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Metric("AUC", eval.auc.format(2))
            Metric("TPR", rates.tpr.format(2))
            Metric("FPR", rates.fpr.format(2))
            Metric("Threshold", state.threshold.format(3))
        }
        Slider(
            value = state.threshold.toFloat(),
            onValueChange = { vm.setThreshold(it.toDouble()) },
            valueRange = eval.minScore.toFloat()..eval.maxScore.toFloat(),
            modifier = Modifier.widthIn(max = 480.dp),
        )
        Text(
            "Score = cos(image, positive) − cos(image, negative). Prompts embedded in ${eval.promptMs} ms.",
            style = MaterialTheme.typography.bodySmall,
        )
        RocChart(eval.roc, rates, Modifier.size(220.dp))
    }
}

@Composable
private fun Metric(label: String, value: String) {
    Card {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, style = MaterialTheme.typography.labelSmall)
            Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun RocChart(roc: List<RocPoint>, current: Rates, modifier: Modifier) {
    val line = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    val axis = MaterialTheme.colorScheme.outline
    Column {
        Text("ROC (TPR vs FPR)", style = MaterialTheme.typography.labelMedium)
        Canvas(modifier.padding(4.dp)) {
            fun pt(fpr: Double, tpr: Double) = Offset((fpr * size.width).toFloat(), ((1 - tpr) * size.height).toFloat())
            for (i in 1..4) {
                val f = i / 5f
                drawLine(grid, Offset(f * size.width, 0f), Offset(f * size.width, size.height))
                drawLine(grid, Offset(0f, f * size.height), Offset(size.width, f * size.height))
            }
            drawRect(axis, style = Stroke(1.dp.toPx()))
            drawLine(axis, pt(0.0, 0.0), pt(1.0, 1.0), pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 8f)))
            val path = Path().apply {
                roc.forEachIndexed { i, p -> pt(p.fpr, p.tpr).let { if (i == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) } }
            }
            drawPath(path, line, style = Stroke(2.dp.toPx()))
            drawCircle(line, radius = 6.dp.toPx(), center = pt(current.fpr, current.tpr))
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun XrayTile(sample: Sample, score: Double?, threshold: Double) {
    val image by produceState<ImageBitmap?>(null, sample.imageId) {
        value = Dataset.imageBytes(sample.imageId).decodeToImageBitmap()
    }
    val predicted = score?.let { it >= threshold }
    val disagrees = predicted != null && predicted != sample.present
    val shape = RoundedCornerShape(8.dp)
    Column(
        Modifier
            .clip(shape)
            .border(if (disagrees) 2.dp else 1.dp, if (disagrees) Disagree else MaterialTheme.colorScheme.outlineVariant, shape),
    ) {
        Box(Modifier.fillMaxWidth().aspectRatio(1f).background(Color.Black)) {
            image?.let {
                Image(it, contentDescription = "Chest X-ray ${sample.imageId}", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
            }
        }
        FlowRow(Modifier.padding(6.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Badge(if (sample.present) "present" else "absent", if (sample.present) PresentBadge else MaterialTheme.colorScheme.surfaceVariant)
            if (predicted != null) {
                Badge(
                    "AI: ${if (predicted) "present" else "absent"}",
                    if (disagrees) Disagree.copy(alpha = 0.2f) else MaterialTheme.colorScheme.surfaceVariant,
                )
            }
        }
        score?.let {
            Text("score ${it.format(3)}", style = MaterialTheme.typography.labelSmall, modifier = Modifier.padding(start = 6.dp, bottom = 6.dp))
        }
    }
}

@Composable
private fun Badge(text: String, color: Color) {
    Text(
        text,
        style = MaterialTheme.typography.labelSmall,
        color = if (color == PresentBadge) Color.Black else MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.clip(RoundedCornerShape(50)).background(color).padding(horizontal = 8.dp, vertical = 2.dp),
    )
}

internal fun Double.format(decimals: Int): String {
    if (isNaN()) return "–"
    var factor = 1.0
    repeat(decimals) { factor *= 10 }
    val rounded = (this * factor).roundToInt() / factor
    val text = rounded.toString()
    val dot = text.indexOf('.')
    return if (dot < 0) text + "." + "0".repeat(decimals) else text.padEnd(dot + 1 + decimals, '0')
}
