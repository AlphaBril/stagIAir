/**
 * AI Provider interface
 *
 * Any LLM backend (OpenAI, Anthropic, Ollama, etc.) must implement
 * this interface to be usable by StagIAire.
 *
 * Two levels of capability:
 *  - complete()  → code generation / longer tasks (smart model)
 *  - instruct()  → fast intent classification (fast model, optional)
 */

/**
 * Configuration passed to a provider factory.
 */
export interface AIProviderConfig {
  apiKey: string;
  model: string;
  endpoint?: string;
}

/**
 * The contract every AI provider must fulfil.
 */
export interface AIProvider {
  /** Human-readable name shown in the UI */
  readonly name: string;

  /**
   * Send a prompt and receive the full completion text.
   * Used for code generation and longer reasoning tasks.
   */
  complete(prompt: string): Promise<string>;

  /**
   * Optional fast-path for intent classification.
   * If not implemented, the regex parser is used instead.
   */
  instruct?(text: string): Promise<string>;
}

/**
 * Factory function signature that providers export.
 * The registry calls this to instantiate a provider.
 */
export type AIProviderFactory = (config: AIProviderConfig) => AIProvider;
