package com.google.ai.edge.gallery.runtime.enn

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.runtime.CleanUpListener
import com.google.ai.edge.gallery.runtime.LlmModelHelper
import com.google.ai.edge.gallery.runtime.ResultListener
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ToolProvider
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import kotlin.concurrent.thread
import kotlinx.coroutines.CoroutineScope

private const val TAG = "BoxEnnNpu"
private const val DEFAULT_BUNDLE = "/data/data/com.termux/files/home/lfm3seg"

/**
 * Box: LFM3 on the Exynos 2400 NPU through a root helper process (lfm3npu, shipped in assets).
 *
 * The imported model file is a small text file ending in ".enn" whose first line is the bundle
 * directory (seg_XX.nnc, config.txt, seg.txt, embed_f16.bin, vocab.txt, merges.txt, added.txt).
 * The helper runs via `su` because the ENN user driver needs NPU device access.
 */
object EnnNpuModelHelper : LlmModelHelper {

  private class Session(
    val proc: Process,
    val writer: BufferedWriter,
    val reader: BufferedReader,
    val tok: Lfm3Tokenizer,
    val vocab: Int,
  ) {
    val ctx = ArrayList<Int>()          // tokens the helper has processed (prompt + generated)
    var systemPrompt: String = ""
    @Volatile var busy = false
  }

  private val sessions = HashMap<String, Session>()

  private fun suRead(path: String): ByteArray {
    val p = ProcessBuilder("su", "-c", "cat '$path'").start()
    val bytes = p.inputStream.readBytes()
    p.waitFor()
    if (p.exitValue() != 0) throw IllegalStateException("cannot read $path (root)")
    return bytes
  }

  private fun extractHelper(context: Context): File {
    val out = File(context.filesDir, "lfm3npu")
    context.assets.open("lfm3npu").use { inp ->
      val bytes = inp.readBytes()
      if (!out.exists() || out.length() != bytes.size.toLong()) out.writeBytes(bytes)
    }
    out.setExecutable(true, false)
    out.setReadable(true, false)
    return out
  }

  private fun contentsText(c: Contents?): String {
    if (c == null) return ""
    // Contents/Content come from litertlm; read text parts reflectively to stay API-agnostic
    return try {
      val list = c.javaClass.methods.firstOrNull { it.parameterCount == 0 && List::class.java.isAssignableFrom(it.returnType) }
        ?.invoke(c) as? List<*> ?: return ""
      list.mapNotNull { item ->
        item?.javaClass?.methods?.firstOrNull { it.name == "getText" && it.parameterCount == 0 }?.invoke(item) as? String
      }.joinToString("\n")
    } catch (e: Exception) { "" }
  }

  override fun initialize(
    context: Context,
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    onDone: (String) -> Unit,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    coroutineScope: CoroutineScope?,
  ) {
    thread(name = "enn-init") {
      try {
        cleanUpSession(model.name)
        val spec = File(model.getPath(context = context)).readLines().map { it.trim() }.firstOrNull { it.isNotEmpty() && !it.startsWith("#") }
        val bundle = spec ?: DEFAULT_BUNDLE
        Log.d(TAG, "bundle dir: $bundle")
        val vocab = String(suRead("$bundle/vocab.txt"), Charsets.UTF_8).split('\n')
        val merges = String(suRead("$bundle/merges.txt"), Charsets.UTF_8).split('\n')
        val added = String(suRead("$bundle/added.txt"), Charsets.UTF_8).split('\n')
        val tok = Lfm3Tokenizer(vocab, merges, added)
        val bin = extractHelper(context)
        val cmd = "LD_LIBRARY_PATH=/vendor/lib64 '${bin.absolutePath}' '$bundle'"
        val proc = ProcessBuilder("su", "-c", cmd).start()
        thread(name = "enn-stderr", isDaemon = true) {
          proc.errorStream.bufferedReader().forEachLine { Log.i(TAG, it) }
        }
        val reader = BufferedReader(InputStreamReader(proc.inputStream, Charsets.UTF_8))
        val writer = BufferedWriter(OutputStreamWriter(proc.outputStream, Charsets.UTF_8))
        var vocabSize = 0
        while (true) {
          val line = reader.readLine() ?: throw IllegalStateException("NPU helper exited (root denied or crash)")
          Log.d(TAG, line)
          if (line.startsWith("READY")) { vocabSize = line.substringAfter(' ').trim().toIntOrNull() ?: 0; break }
          if (line.startsWith("ERR")) throw IllegalStateException(line.removePrefix("ERR").trim())
        }
        val s = Session(proc, writer, reader, tok, vocabSize)
        s.systemPrompt = contentsText(systemInstruction)
        sessions[model.name] = s
        model.instance = s
        onDone("")
      } catch (e: Exception) {
        Log.e(TAG, "init failed", e)
        onDone(e.message ?: "NPU init failed")
      }
    }
  }

  override fun resetConversation(
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
  ) {
    val s = sessions[model.name] ?: return
    synchronized(s) {
      s.ctx.clear()
      if (systemInstruction != null) s.systemPrompt = contentsText(systemInstruction)
    }
  }

  private fun cleanUpSession(name: String) {
    val s = sessions.remove(name) ?: return
    try { s.writer.write("QUIT\n"); s.writer.flush() } catch (_: Exception) {}
    try { s.proc.destroy() } catch (_: Exception) {}
  }

  override fun cleanUp(model: Model, onDone: () -> Unit) {
    cleanUpSession(model.name)
    model.instance = null
    onDone()
  }

  override fun stopResponse(model: Model) {
    val s = sessions[model.name] ?: return
    if (!s.busy) return
    try { synchronized(s.writer) { s.writer.write("STOP\n"); s.writer.flush() } } catch (_: Exception) {}
  }

  override fun runInference(
    model: Model,
    input: String,
    resultListener: ResultListener,
    cleanUpListener: CleanUpListener,
    onError: (message: String) -> Unit,
    images: List<Bitmap>,
    audioClips: List<ByteArray>,
    coroutineScope: CoroutineScope?,
    extraContext: Map<String, String>?,
  ) {
    val s = sessions[model.name]
    if (s == null) { onError("NPU helper not initialized for ${model.name}"); return }
    val maxNew = model.getIntConfigValue(key = ConfigKeys.MAX_TOKENS, defaultValue = 512).coerceIn(16, 2048)
    val topK = model.getIntConfigValue(key = ConfigKeys.TOPK, defaultValue = 40)
    val topP = model.getFloatConfigValue(key = ConfigKeys.TOPP, defaultValue = 0.95f)
    val temperature = model.getFloatConfigValue(key = ConfigKeys.TEMPERATURE, defaultValue = 0.3f)
    thread(name = "enn-gen") {
      synchronized(s) {
        s.busy = true
        try {
          val turn = StringBuilder()
          if (s.ctx.isEmpty()) {
            turn.append("<|startoftext|>")
            if (s.systemPrompt.isNotBlank()) turn.append("<|im_start|>system\n").append(s.systemPrompt).append("<|im_end|>\n")
          } else {
            turn.append("<|im_end|>\n")
          }
          turn.append("<|im_start|>user\n").append(input).append("<|im_end|>\n<|im_start|>assistant\n<think></think>")
          val ids = ArrayList(s.ctx).apply { addAll(s.tok.encode(turn.toString()).toList()) }
          val line = buildString {
            append("GEN ").append(maxNew).append(' ').append(temperature).append(' ').append(topK).append(' ')
              .append(topP).append(' ').append((System.nanoTime() and 0x7fffffff)).append(' ')
            ids.joinTo(this, " ")
            append('\n')
          }
          synchronized(s.writer) { s.writer.write(line); s.writer.flush() }
          val stream = Lfm3Tokenizer.Stream(s.tok)
          val stopIds = setOfNotNull(s.tok.idOf("<|im_end|>"), s.tok.idOf("<|im_start|>"), s.tok.idOf("<|endoftext|>"))
          val generated = ArrayList<Int>()
          while (true) {
            val l = s.reader.readLine() ?: throw IllegalStateException("NPU helper exited")
            when {
              l.startsWith("T ") -> {
                val id = l.substring(2).trim().toInt()
                if (id in stopIds) continue
                generated.add(id)
                val text = stream.push(id)
                if (text.isNotEmpty()) resultListener(text, false, null)
              }
              l.startsWith("END") -> {
                Log.i(TAG, "gen stats (new, ms/tok, fed, prefill ms): $l")
                break
              }
              l.startsWith("ERR") -> throw IllegalStateException(l.removePrefix("ERR").trim())
            }
          }
          val tail = stream.flush()
          s.ctx.clear(); s.ctx.addAll(ids); s.ctx.addAll(generated)
          resultListener(tail, true, null)
        } catch (e: Exception) {
          Log.e(TAG, "inference failed", e)
          s.ctx.clear()
          onError(e.message ?: "NPU inference failed")
        } finally {
          s.busy = false
        }
      }
    }
  }
}
