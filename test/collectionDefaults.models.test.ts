import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { config, type ResolvedConfig } from "../src/config.js";
import { buildCreateCollectionInput } from "../src/http/collectionValidation.js";

/**
 * The server-wide defaults for the embedding model and the reranker of a NEW collection (the settings
 * defaultEmbeddingModel / defaultRerankModel, New collections): inherited when the creation input does not choose,
 * never overriding an explicit choice — and falling back when the configured model is no longer known.
 */
describe("creation-time model defaults (buildCreateCollectionInput)", () => {
  function runtimeConfigWith(defaults: { embedding?: string; reranker?: string }): ResolvedConfig {
    const runtimeConfig = structuredClone(config);
    runtimeConfig.collectionDefaults.defaultEmbeddingModel = defaults.embedding ?? "";
    runtimeConfig.collectionDefaults.defaultRerankModel = defaults.reranker ?? "";
    return runtimeConfig;
  }

  it("no default configured: exactly the legacy behaviour (built-in embedding, no reranker)", () => {
    const input = buildCreateCollectionInput({ displayName: "c" }, runtimeConfigWith({}));
    assert.equal(input.embeddingModel, "onnx-community/embeddinggemma-2-ONNX");
    assert.equal(input.embeddingProvider, "builtin");
    assert.equal(input.rerankModel, undefined);
  });

  it("a configured reranker is inherited when the input does not choose one", () => {
    const input = buildCreateCollectionInput(
      { displayName: "c" },
      runtimeConfigWith({ reranker: "Horizon-Labs/multilingual-reranker-small" }),
    );
    assert.equal(input.rerankModel, "Horizon-Labs/multilingual-reranker-small");
  });

  it("an explicit choice always wins: null stays off, a model stays the model", () => {
    const runtimeConfig = runtimeConfigWith({ reranker: "Horizon-Labs/multilingual-reranker-small" });
    assert.equal(buildCreateCollectionInput({ displayName: "c", rerankModel: null }, runtimeConfig).rerankModel, null);
    assert.equal(
      buildCreateCollectionInput({ displayName: "c", rerankModel: "Horizon-Labs/multilingual-reranker-small" }, runtimeConfig).rerankModel,
      "Horizon-Labs/multilingual-reranker-small",
    );
  });

  it("a configured embedding model is inherited for the built-in provider only", () => {
    const runtimeConfig = runtimeConfigWith({ embedding: "onnx-community/embeddinggemma-2-ONNX" });
    assert.equal(buildCreateCollectionInput({ displayName: "c" }, runtimeConfig).embeddingModel, "onnx-community/embeddinggemma-2-ONNX");
    // openai-compatible collections get their model from their service, never from this default.
    const openai = buildCreateCollectionInput({ displayName: "c", embeddingProvider: "openai-compatible" }, runtimeConfig);
    assert.equal(openai.embeddingModel, "");
  });

  it("an explicit embedding model wins over the configured default", () => {
    const input = buildCreateCollectionInput(
      { displayName: "c", embeddingModel: "onnx-community/embeddinggemma-2-ONNX" },
      runtimeConfigWith({ embedding: "some-removed-model" }),
    );
    assert.equal(input.embeddingModel, "onnx-community/embeddinggemma-2-ONNX");
  });

  it("a configured default whose model is gone falls back instead of failing creation", () => {
    const runtimeConfig = runtimeConfigWith({ embedding: "removed/embedding-model", reranker: "removed/reranker" });
    const input = buildCreateCollectionInput({ displayName: "c" }, runtimeConfig);
    assert.equal(input.embeddingModel, "onnx-community/embeddinggemma-2-ONNX");
    assert.equal(input.rerankModel, undefined);
  });
});
