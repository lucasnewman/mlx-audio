// Studio requests one verbose_json document. Keep only the viewer fields so
// token arrays and model diagnostics don't take up space in local storage.
type Segment = {
  readonly start: number
  readonly end: number
  readonly text: string
}

type Transcription = {
  readonly text: string
  readonly segments?: readonly Segment[]
  readonly language?: string
  readonly duration?: number
}

function languageLabel(value: unknown): string | undefined {
  if (typeof value === "string") return value
  if (!Array.isArray(value)) return undefined

  // Qwen3-ASR returns one language per chunk, with null for silence.
  const languages = new Set<string>()
  for (const entry of value) {
    const language = typeof entry === "string" ? entry.trim() : ""
    if (language) languages.add(language)
  }
  return [...languages].join(", ") || undefined
}

function isTime(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
}

function isSegment(value: unknown): value is Segment {
  return (
    typeof value === "object" &&
    value !== null &&
    "text" in value &&
    typeof value.text === "string" &&
    "start" in value &&
    isTime(value.start) &&
    "end" in value &&
    isTime(value.end) &&
    value.end >= value.start
  )
}

export async function readTranscription(response: Response): Promise<Transcription> {
  if (!response.ok) throw new Error(`Transcription failed with HTTP ${response.status}`)

  const data: unknown = await response.json()
  if (!data || typeof data !== "object" || !("text" in data) || typeof data.text !== "string") {
    throw new Error("Invalid transcription response")
  }

  const language = "language" in data ? languageLabel(data.language) : undefined
  // Fall back to the full text if only part of the transcript has timestamps.
  const segments: unknown[] = "segments" in data && Array.isArray(data.segments) ? data.segments : []
  return {
    text: data.text,
    ...(language !== undefined ? { language } : {}),
    ...("duration" in data && isTime(data.duration) ? { duration: data.duration } : {}),
    ...(segments.length && segments.every(isSegment)
      ? { segments: segments.map(({ text, start, end }) => ({ text, start, end })) }
      : {}),
  }
}
