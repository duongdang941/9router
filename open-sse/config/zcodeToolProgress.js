// ZCode uses the OpenAI chat-completions protocol while routing through
// Antigravity. Periodically emit visible progress without ending the tool loop.
export const ZCODE_TOOL_PROGRESS_INTERVAL = 24;
export const ZCODE_TOOL_PROGRESS_MESSAGE_TEMPLATE = "Em đã kiểm tra {toolCallCount} bước, đang tiếp tục phân tích…";
const ZCODE_TOOL_PROGRESS_MESSAGE_PATTERN = /^Em đã kiểm tra \d+ bước, đang tiếp tục phân tích…$/;

export function formatZCodeToolProgressMessage(toolCallCount) {
  return ZCODE_TOOL_PROGRESS_MESSAGE_TEMPLATE.replace("{toolCallCount}", String(toolCallCount));
}

// The progress chunk exists only for the ZCode UI. It must not be replayed to
// the model on the next request, where it could look like a self-instruction
// to keep working indefinitely.
export function isZCodeToolProgressMessage(content) {
  return typeof content === "string" && ZCODE_TOOL_PROGRESS_MESSAGE_PATTERN.test(content.trim());
}
