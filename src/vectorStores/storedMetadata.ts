/**
 * The stored form of a chunk's metadata that every adapter keeps (the data contract in docs/architecture.md, "Vector
 * store adapter"): flat, with `loc.lines` stored as `locFrom`/`locTo`, and a search giving `loc` back only when both
 * are truthy — exactly what the Chroma adapter does for the indexes LangChain's community class wrote. The Chroma
 * adapter keeps its own copy of these rules next to the wire format it pins; the other adapters use these.
 */

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Metadata as a database stores it: `loc.lines.from/to` flat as `locFrom`/`locTo`, `loc` itself left out. With
 * `stripNul`, the NUL character is removed from string values (PostgreSQL's jsonb cannot hold it).
 */
export function toStoredMetadata(metadata: unknown, options: { stripNul?: boolean } = {}): Record<string, unknown> {
  const source = isRecord(metadata) ? metadata : {};
  const loc = source.loc;
  const lines = isRecord(loc) ? loc.lines : undefined;
  const locFrom = isRecord(lines) ? lines.from : undefined;
  const locTo = isRecord(lines) ? lines.to : undefined;
  const stored: Record<string, unknown> = {
    ...source,
    ...(locFrom !== undefined ? { locFrom } : {}),
    ...(locTo !== undefined ? { locTo } : {}),
  };
  if (stored.loc) delete stored.loc;
  if (options.stripNul) {
    for (const [key, value] of Object.entries(stored)) {
      if (typeof value === "string") stored[key] = value.replace(/\u0000/g, "");
    }
  }
  return stored;
}

/** Stored metadata as a search returns it: `loc.lines` rebuilt when both stored keys are truthy. */
export function toSearchedMetadata(stored: unknown): Record<string, unknown> {
  let metadata = isRecord(stored) ? { ...stored } : {};
  if (metadata.locFrom && metadata.locTo) {
    metadata = { ...metadata, loc: { lines: { from: metadata.locFrom, to: metadata.locTo } } };
    delete metadata.locFrom;
    delete metadata.locTo;
  }
  return metadata;
}
