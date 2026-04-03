/**
 * AI Provider registry
 *
 * Maintains a map of provider name → factory function.
 * New providers are registered here; the active provider is resolved
 * from the user's VS Code settings at call time.
 *
 * To add a new provider:
 *  1. Create src/ai/providers/<name>.ts implementing AIProvider
 *  2. Call registerProvider() in that file's init
 *  3. Add the name to the enum in package.json contributes.configuration
 */

import * as vscode from "vscode";
import type { AIProvider, AIProviderFactory, AIProviderConfig } from "./provider";

/** Internal map of registered provider factories */
const factories = new Map<string, AIProviderFactory>();

/**
 * Register a new AI provider factory under the given name.
 */
export function registerProvider(name: string, factory: AIProviderFactory): void {
  factories.set(name, factory);
}

/**
 * Resolve and instantiate the active provider based on the user's settings.
 * Returns null if no provider is configured or the provider name is unknown.
 */
export function getProvider(): AIProvider | null {
  const config = vscode.workspace.getConfiguration("stagiaire.ai");
  const providerName = config.get<string>("provider", "none");

  if (providerName === "none") {
    return null;
  }

  const factory = factories.get(providerName);
  if (!factory) {
    return null;
  }

  const providerConfig: AIProviderConfig = {
    apiKey: config.get<string>("apiKey", ""),
    model: config.get<string>("model", ""),
    endpoint: config.get<string>("endpoint", ""),
  };

  return factory(providerConfig);
}
