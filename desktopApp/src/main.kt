package dev.johnoreilly.biomedembed

import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState

fun main() = application {
    Window(
        onCloseRequest = ::exitApplication,
        title = "Zero-shot CXR · EmbeddingGemma for Biomedicine",
        state = rememberWindowState(width = 1100.dp, height = 900.dp),
    ) {
        App(createEmbedder = ::createDesktopEmbedder)
    }
}
