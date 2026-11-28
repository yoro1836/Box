package com.google.ai.edge.gallery.runtime.enn

import java.io.ByteArrayOutputStream
import java.util.regex.Pattern

/**
 * Box: byte-level BPE tokenizer for LFM3 (Llama-3 style pre-tokenizer, ignore_merges).
 *
 * Loaded from compact text files exported from tokenizer.json:
 *  vocab.txt  : one byte-level token per line, line index = id
 *  merges.txt : "a b" per line, line index = merge rank
 *  added.txt  : "id<TAB>content" per line (special / added tokens, matched before BPE)
 */
class Lfm3Tokenizer(vocabLines: List<String>, mergeLines: List<String>, addedLines: List<String>) {
  private val idToToken: Array<String> = vocabLines.toTypedArray()
  private val tokenToId = HashMap<String, Int>(idToToken.size * 2).apply { idToToken.forEachIndexed { i, t -> put(t, i) } }
  private val mergeRank = HashMap<String, Int>(mergeLines.size * 2).apply {
    mergeLines.forEachIndexed { i, m -> if (m.isNotEmpty()) put(m, i) }
  }
  private val added: List<Pair<String, Int>> =
    addedLines.filter { it.contains('\t') }.map { val p = it.split('\t', limit = 2); p[1] to p[0].toInt() }
      .sortedByDescending { it.first.length }
  private val addedById: Map<Int, String> = added.associate { it.second to it.first }
  private val cache = HashMap<String, IntArray>()

  private val pattern: Pattern = Pattern.compile(
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    Pattern.UNICODE_CHARACTER_CLASS,
  )

  fun idOf(content: String): Int? = added.firstOrNull { it.first == content }?.second ?: tokenToId[content]

  fun encode(text: String): IntArray {
    val out = ArrayList<Int>()
    var i = 0
    var segStart = 0
    while (i < text.length) {
      val hit = added.firstOrNull { text.startsWith(it.first, i) }
      if (hit != null) {
        if (segStart < i) encodePlain(text.substring(segStart, i), out)
        out.add(hit.second)
        i += hit.first.length
        segStart = i
      } else {
        i++
      }
    }
    if (segStart < text.length) encodePlain(text.substring(segStart), out)
    return out.toIntArray()
  }

  private fun encodePlain(text: String, out: MutableList<Int>) {
    val m = pattern.matcher(text)
    while (m.find()) {
      val piece = m.group()
      val ids = cache.getOrPut(piece) { bpe(toByteLevel(piece.toByteArray(Charsets.UTF_8))) }
      for (id in ids) out.add(id)
    }
  }

  private fun bpe(word: String): IntArray {
    tokenToId[word]?.let { return intArrayOf(it) }  // ignore_merges: whole word in vocab
    val parts = ArrayList<String>(word.length)
    var k = 0
    while (k < word.length) {
      val cp = word.codePointAt(k); val n = Character.charCount(cp)
      parts.add(word.substring(k, k + n)); k += n
    }
    while (parts.size > 1) {
      var best = Int.MAX_VALUE; var bi = -1
      for (j in 0 until parts.size - 1) {
        val r = mergeRank[parts[j] + " " + parts[j + 1]] ?: continue
        if (r < best) { best = r; bi = j }
      }
      if (bi < 0) break
      parts[bi] = parts[bi] + parts[bi + 1]
      parts.removeAt(bi + 1)
    }
    return parts.map { tokenToId[it] ?: 0 }.toIntArray()
  }

  /** bytes of one token (added tokens decode to their literal content) */
  fun tokenBytes(id: Int): ByteArray {
    addedById[id]?.let { return it.toByteArray(Charsets.UTF_8) }
    val t = idToToken.getOrNull(id) ?: return ByteArray(0)
    val bos = ByteArrayOutputStream()
    var k = 0
    while (k < t.length) {
      val cp = t.codePointAt(k); k += Character.charCount(cp)
      val b = UNICODE_TO_BYTE[cp]
      if (b != null) bos.write(b) else bos.write(String(Character.toChars(cp)).toByteArray(Charsets.UTF_8))
    }
    return bos.toByteArray()
  }

  /** incremental UTF-8 decoder for streamed tokens */
  class Stream(private val tok: Lfm3Tokenizer) {
    private val pending = ByteArrayOutputStream()
    fun push(id: Int): String {
      pending.write(tok.tokenBytes(id))
      val b = pending.toByteArray()
      val cut = completeUtf8Prefix(b)
      if (cut == 0) return ""
      pending.reset(); pending.write(b, cut, b.size - cut)
      return String(b, 0, cut, Charsets.UTF_8)
    }
    fun flush(): String { val s = String(pending.toByteArray(), Charsets.UTF_8); pending.reset(); return s }
  }

  companion object {
    private val BYTE_TO_UNICODE = IntArray(256)
    private val UNICODE_TO_BYTE = HashMap<Int, Int>()

    init {
      val bs = ArrayList<Int>()
      for (b in '!'.code..'~'.code) bs.add(b)
      for (b in 0xA1..0xAC) bs.add(b)
      for (b in 0xAE..0xFF) bs.add(b)
      val cs = ArrayList(bs)
      var n = 0
      for (b in 0..255) if (b !in bs) { bs.add(b); cs.add(256 + n); n++ }
      for (i in bs.indices) { BYTE_TO_UNICODE[bs[i]] = cs[i]; UNICODE_TO_BYTE[cs[i]] = bs[i] }
    }

    fun toByteLevel(bytes: ByteArray): String {
      val sb = StringBuilder(bytes.size)
      for (b in bytes) sb.appendCodePoint(BYTE_TO_UNICODE[b.toInt() and 0xFF])
      return sb.toString()
    }

    /** length of the longest prefix that ends on a complete UTF-8 sequence */
    fun completeUtf8Prefix(b: ByteArray): Int {
      var i = b.size - 1
      var back = 0
      while (i >= 0 && back < 4) {
        val c = b[i].toInt() and 0xFF
        if (c and 0xC0 != 0x80) {
          val need = when { c < 0x80 -> 1; c >= 0xF0 -> 4; c >= 0xE0 -> 3; c >= 0xC0 -> 2; else -> 1 }
          return if (back + 1 >= need) b.size else i
        }
        i--; back++
      }
      return b.size
    }
  }
}
