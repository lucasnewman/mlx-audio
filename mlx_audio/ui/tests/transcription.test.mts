// Run from mlx_audio/ui with node --experimental-strip-types --test tests/transcription.test.mts
import assert from "node:assert/strict"
import test from "node:test"

import { readTranscription } from "../app/speech-to-text/api.ts"

test("reads the final document without a newline and stores only viewer fields", async () => {
  const segment = { text: "今天", start: 0, end: 1 }
  const input = { text: "今天", language: "zh", duration: 1, segments: [{ ...segment, tokens: [42] }] }
  const bytes = new TextEncoder().encode(JSON.stringify(input))
  const stream = new ReadableStream({
    start(controller) {
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
      controller.close()
    },
  })
  assert.deepEqual(await readTranscription(new Response(stream)), { ...input, segments: [segment] })
})

test("keeps Qwen3-ASR chunk languages in the viewer's language label", async () => {
  const segment = { text: "Bonjour", start: 0, end: 1 }
  const input = {
    text: segment.text,
    language: ["French"],
    segments: [{ ...segment, language: "French" }],
  }
  assert.deepEqual(await readTranscription(Response.json(input)), {
    text: segment.text,
    language: "French",
    segments: [segment],
  })

  const text = "Bonjour. Hello."
  const language = [null, "French", "English", " French "]
  assert.deepEqual(await readTranscription(Response.json({ text, language })), {
    text,
    language: "French, English",
  })
  for (const language of [[], [null], [" ", 42]]) {
    assert.deepEqual(await readTranscription(Response.json({ text, language })), { text })
  }
})

test("keeps the complete text when segment timing is unavailable", async () => {
  const text = "First. Second."
  const first = { text: "First.", start: 0, end: 1 }
  for (const segments of [
    null,
    [],
    [first, { text: "Second." }],
    [first, { text: "Second.", start: 2, end: 1 }],
  ]) {
    assert.deepEqual(await readTranscription(Response.json({ text, segments })), { text })
  }
  assert.deepEqual(await readTranscription(Response.json({ text: "" })), { text: "" })
})

test("rejects server failures and malformed results", async () => {
  await assert.rejects(readTranscription(Response.json({ text: "error" }, { status: 503 })), /503/)
  await assert.rejects(readTranscription(new Response("{")), SyntaxError)
  for (const value of [null, {}, { text: 5 }]) {
    await assert.rejects(readTranscription(Response.json(value)), /Invalid transcription/)
  }
})
