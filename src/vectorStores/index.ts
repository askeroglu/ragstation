import type { ResolvedConfig } from "../config.js";
import { chromaVectorStoreAdapter, createChromaVectorStoreAdapter } from "./chroma.js";
import { createPgvectorVectorStoreAdapter } from "./pgvector.js";
import type { VectorStoreAdapter } from "./types.js";

/**
 * The one place that chooses the vector database: the machine setting RAG_VECTOR_STORE (`runtimeConfig.vectorStore`,
 * default chroma). One adapter per config object, so the server, the job runner, the HTTP routers and `npm run index`
 * share it; tests that need their own build an adapter directly.
 */
const adapters = new WeakMap<ResolvedConfig, VectorStoreAdapter>();

export function vectorStoreAdapterFor(runtimeConfig: ResolvedConfig): VectorStoreAdapter {
  if (runtimeConfig.vectorStore !== "pgvector") return chromaVectorStoreAdapter(runtimeConfig);
  let adapter = adapters.get(runtimeConfig);
  if (!adapter) {
    adapter = createPgvectorVectorStoreAdapter(runtimeConfig);
    adapters.set(runtimeConfig, adapter);
  }
  return adapter;
}

/**
 * A new adapter of the configured database, not shared: for a process that owns it and closes it when done
 * (`npm run index`).
 */
export function createVectorStoreAdapter(runtimeConfig: ResolvedConfig): VectorStoreAdapter {
  return runtimeConfig.vectorStore === "pgvector"
    ? createPgvectorVectorStoreAdapter(runtimeConfig)
    : createChromaVectorStoreAdapter(runtimeConfig);
}

/**
 * The address of the vector store as `GET /ready` and its messages show it. A PostgreSQL connection string carries a
 * user and a password (and may carry more in its query), so only its scheme, host, port and database are shown.
 */
export function vectorStoreDisplayUrl(runtimeConfig: ResolvedConfig): string {
  if (runtimeConfig.vectorStore !== "pgvector" || !runtimeConfig.pgvectorUrl) return runtimeConfig.chromaUrl;
  try {
    const url = new URL(runtimeConfig.pgvectorUrl);
    return `${url.protocol}//${url.host}${url.pathname}`;
  } catch {
    return "postgres://";
  }
}

